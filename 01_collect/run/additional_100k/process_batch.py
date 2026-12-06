"""Process one verified batch from collection through the classifier split."""
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import hashlib, json, os, subprocess, sys, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image

ROOT=next(p for p in (Path.cwd().resolve(),*Path.cwd().resolve().parents) if (p/'IMPLEMENTATION_PLAN.md').is_file())
PYTHON=ROOT/'.venv/Scripts/python.exe'
assert PYTHON.is_file(), f'Project venv not found: {PYTHON}'
BATCH_ID=os.environ.get('NEWS_BATCH_ID','batch_0001')
BATCH_NUMBER=int(BATCH_ID.rsplit('_',1)[-1])
RUN_NAME=os.environ.get('NEWS_RUN_NAME','additional_100k')
COLLECT_DIR=Path(os.environ.get('NEWS_BATCH_DIR',str(ROOT/'01_collect/run/additional_100k')))
COLLECTED=COLLECT_DIR/'batches'/f'{BATCH_ID}.csv'

def sha256_file(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()

def run_streamed(command, log_path):
 log_path=Path(log_path); log_path.parent.mkdir(parents=True,exist_ok=True)
 with log_path.open('a',encoding='utf-8',buffering=1) as log:
  proc=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  for line in proc.stdout:
   print(line,end='',flush=True); log.write(line)
  result=proc.wait()
 if result: raise subprocess.CalledProcessError(result,command)

snapshot=json.loads((COLLECT_DIR/'accepted_snapshot.json').read_text(encoding='utf-8'))
entry=next(item for item in snapshot['batches'] if item['file']==f'batches/{BATCH_ID}.csv')
BATCH_SIZE=entry['rows']
assert sha256_file(COLLECTED)==entry['sha256'], f'Changed snapshot batch: {BATCH_ID}'
collected_rows=sum(len(chunk) for chunk in pd.read_csv(COLLECTED,chunksize=5000))
print(f'{BATCH_ID}: {collected_rows:,} accepted-English snapshot rows; SHA-256 {sha256_file(COLLECTED)}')
assert collected_rows==BATCH_SIZE, f'Expected exactly {BATCH_SIZE:,} rows in immutable batch {BATCH_ID}'

CLEAN=ROOT/'02_clean/run'/RUN_NAME/BATCH_ID
CLEAN.mkdir(parents=True,exist_ok=True)
CLEAN_PARQUET=CLEAN/'clean.parquet'
CLEAN_MANIFEST=CLEAN/'clean_manifest.json'
source_hash=sha256_file(COLLECTED)
needs_clean=True
if CLEAN_PARQUET.is_file() and CLEAN_MANIFEST.is_file():
 old=json.loads(CLEAN_MANIFEST.read_text(encoding='utf-8'))
 needs_clean=old.get('input_sha256') != source_hash
if needs_clean:
 run_streamed([str(PYTHON),'-u',str(ROOT/'02_clean/run/preprocess_clean.py'),'--input',str(COLLECTED),'--output',str(CLEAN_PARQUET)],CLEAN/'preprocess.log')
manifest=json.loads(CLEAN_MANIFEST.read_text(encoding='utf-8'))
assert manifest['input_sha256']==source_hash
print({k:manifest[k] for k in ['raw_rows','clean_rows','rejected_rows','rejected_by_reason'] if k in manifest})
print('Clean Parquet:',CLEAN_PARQUET)
display(Image(filename=str(CLEAN/'cleaned_dataset_overview.png')))

cleaned=pd.read_parquet(CLEAN_PARQUET,columns=['article_id','source_domain','title','body','story_group_id'])
quality={
 'rows':len(cleaned),'unique_article_ids':int(cleaned.article_id.nunique()),
 'unique_story_groups':int(cleaned.story_group_id.nunique()),
 'missing_title':int(cleaned.title.fillna('').str.strip().eq('').sum()),
 'missing_body':int(cleaned.body.fillna('').str.strip().eq('').sum()),
 'missing_source_domain':int(cleaned.source_domain.fillna('').str.strip().eq('').sum()),
 'input_sha256':source_hash,'clean_output_sha256':sha256_file(CLEAN_PARQUET)}
(CLEAN/'eda_quality.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
display(pd.Series(quality,name='value').to_frame())
cleaned['title_chars']=cleaned.title.fillna('').str.len()
cleaned['body_chars']=cleaned.body.fillna('').str.len()
top_sources=cleaned.source_domain.value_counts().head(20).sort_values()
fig,axes=plt.subplots(1,3,figsize=(17,5))
axes[0].barh(top_sources.index,top_sources.values,color='#386c9b');axes[0].set_title('Top 20 publisher domains');axes[0].set_xlabel('Articles')
axes[1].hist(cleaned.title_chars,bins=40,color='#568f80');axes[1].set_title('Clean title length');axes[1].set_xlabel('Characters')
axes[2].hist(cleaned.body_chars.clip(upper=30000),bins=40,color='#bb8753');axes[2].set_title('Clean body length (capped at 30K)');axes[2].set_xlabel('Characters')
fig.tight_layout();fig.savefig(CLEAN/'cleaned_corpus_eda.png',dpi=160);plt.close()
del cleaned

SUM_RUN=ROOT/'03_nvidia_summarization/run'/RUN_NAME/BATCH_ID
PUB=ROOT/'04_publish_summaries/run'/RUN_NAME/BATCH_ID
SUM_RUN.mkdir(parents=True,exist_ok=True);PUB.mkdir(parents=True,exist_ok=True)
SUMMARY=PUB/'summarized.parquet'
LEDGER=SUM_RUN/'summary_ledger.sqlite3'
summary_audit=PUB/'summary_eda.json'
summary_ready=False
if SUMMARY.is_file() and summary_audit.is_file():
 audit=json.loads(summary_audit.read_text(encoding='utf-8'))
 summary_ready=(audit.get('summary_input_sha256')==sha256_file(CLEAN_PARQUET) and audit.get('valid_4_or_5_sentence_summaries')==audit.get('rows') and audit.get('missing_or_invalid_summaries')==0)
if summary_ready:
 print(f'Reusing verified NVIDIA summaries: {audit["rows"]:,} rows, all valid.')
else:
 if not os.environ.get('NVIDIA_API_KEY') and not (ROOT/'03_nvidia_summarization/NVIDIA_API.env').is_file():
  import getpass
  os.environ['NVIDIA_API_KEY']=getpass.getpass('NVIDIA API key (input is hidden): ')
 models=['nvidia/nemotron-3.5-lightning-30b-a3b','nvidia/nemotron-3-ultra-550b-a55b']
 run_streamed([str(PYTHON),'-u',str(ROOT/'03_nvidia_summarization/run/summarize_articles.py'),'--run','--input',str(CLEAN_PARQUET),'--output',str(SUMMARY),'--ledger-file',str(LEDGER),'--current-cache-only','--concurrency','8','--max-batch-chars','200000','--requests-per-minute','20','--batch-size','64','--parallel-models',*models,'--parallel-weights','0.9','0.1'],SUM_RUN/'summary.log')
print('Published summary parquet:',SUMMARY)
print('Model assignment file:',LEDGER.with_name('model_assignments.csv'))
print('Input SHA-256:',sha256_file(CLEAN_PARQUET))

sys.path.insert(0,str(ROOT/'03_nvidia_summarization/run'))
from summarize_articles import summary_sentences
summaries=pd.read_parquet(SUMMARY)
summary_counts=summaries.summary.fillna('').astype(str).map(lambda x:len(summary_sentences(x)))
summary_valid=summary_counts.isin([4,5]) & summaries.summary.fillna('').astype(str).str.strip().ne('')
summary_eda={
 'rows':len(summaries),'valid_4_or_5_sentence_summaries':int(summary_valid.sum()),
 'missing_or_invalid_summaries':int((~summary_valid).sum()),
 'coverage':float(summary_valid.mean()),'summary_input_sha256':sha256_file(CLEAN_PARQUET),
 'summary_output_sha256':sha256_file(SUMMARY),'summary_method_counts':{str(k):int(v) for k,v in summaries.summary_method.value_counts(dropna=False).to_dict().items()}}
(PUB/'summary_eda.json').write_text(json.dumps(summary_eda,indent=2),encoding='utf-8')
display(pd.Series(summary_eda,name='value').to_frame())
fig,axes=plt.subplots(1,2,figsize=(11,4))
summary_counts.value_counts().sort_index().plot.bar(ax=axes[0],color='#386c9b');axes[0].set(title='Summary sentence counts',xlabel='Sentences',ylabel='Articles')
summaries.summary.fillna('').str.len().clip(upper=1200).hist(bins=40,ax=axes[1],color='#568f80');axes[1].set(title='Summary character length (capped at 1,200)',xlabel='Characters',ylabel='Articles')
fig.tight_layout();fig.savefig(PUB/'summary_quality_eda.png',dpi=160);plt.close()
if not summary_valid.all():
 raise RuntimeError(f'{int((~summary_valid).sum()):,} summaries remain invalid. Rerun the summarization cell to resume pending requests before continuing.')
print('All summaries pass the configured 4–5 sentence rule.')

VECTORS=ROOT/'06_embed_summaries/run'/RUN_NAME/BATCH_ID/'vectors'
VECTORS.mkdir(parents=True,exist_ok=True)
CLUSTER_ENCODER=ROOT/'07_fit_clusters/run/category_prototypes/encoders/bge'
assert CLUSTER_ENCODER.is_dir(), f'Frozen BGE encoder missing: {CLUSTER_ENCODER}'
feature_report=VECTORS/'feature_summary.json'
cached=json.loads(feature_report.read_text(encoding='utf-8')) if feature_report.is_file() else {}
if not feature_report.is_file() or not (VECTORS/'embeddings.npy').is_file() or not (VECTORS/'feature_overview.png').is_file() or cached.get('input_sha256') != sha256_file(SUMMARY) or cached.get('model') != str(CLUSTER_ENCODER):
 run_streamed([str(PYTHON),'-u',str(ROOT/'06_embed_summaries/run/features.py'),'--model',str(CLUSTER_ENCODER),'--input',str(SUMMARY),'--output-dir',str(VECTORS)],VECTORS/'features.log')
feature_meta=json.loads(feature_report.read_text(encoding='utf-8'))
assert feature_meta['features']==['summary'] and feature_meta['rows']==len(summaries) and feature_meta['model']==str(CLUSTER_ENCODER)
assert np.load(VECTORS/'embeddings.npy',mmap_mode='r').shape[0]==len(summaries)
display(pd.Series(feature_meta,name='value').to_frame())
display(Image(filename=str(VECTORS/'feature_overview.png')))

if os.environ.get('NEWS_POOL_BEFORE_SPLIT') == '1':
 summaries[['article_id','story_group_id','summary']].to_csv(VECTORS/'summaries_for_clustering.csv',index=False)
 print('Batch ready for pooled six-category assignment and split.',flush=True)
 raise SystemExit(0)

sys.path.insert(0,str(ROOT/'07_fit_clusters/run/category_prototypes'))
from predict import SummaryPredictor
from sklearn.decomposition import PCA
import plotly.express as px
CLUSTER_OUT=ROOT/'08_name_clusters/run'/RUN_NAME/BATCH_ID
CLUSTER_OUT.mkdir(parents=True,exist_ok=True)
expected=['market','health','sports','world','science','entertainment','politics','technology','energy','other']
model_path=ROOT/'07_fit_clusters/run/category_prototypes/model.pt'
assign_path=CLUSTER_OUT/'cluster_labeled_articles.csv'
manifest_path=CLUSTER_OUT/'assignment_manifest.json'
model_sha=sha256_file(model_path); summary_sha=sha256_file(SUMMARY)
reuse=False
if assign_path.is_file() and manifest_path.is_file():
 saved=json.loads(manifest_path.read_text(encoding='utf-8'))
 reuse=(saved.get('summary_input_sha256')==summary_sha and saved.get('model_sha256')==model_sha and saved.get('model_label_order')==expected and saved.get('output_sha256')==sha256_file(assign_path))
if reuse:
 labeled=pd.read_csv(assign_path)
 reuse=(len(labeled)==len(summaries) and labeled.article_id.is_unique and set(labeled.label.unique())==set(expected))
if reuse:
 print('Reusing verified frozen-model assignments:',len(labeled),flush=True)
 cluster_audit=saved
 label_order=expected
else:
 teacher=SummaryPredictor(ROOT/'07_fit_clusters/run/category_prototypes')
 labels=[]
 for start in range(0,len(summaries),512):
  labels.extend(teacher.predict_many(summaries.summary.iloc[start:start+512].astype(str), fine=True))
  print(f'Cluster model labeled {min(start+512,len(summaries)):,}/{len(summaries):,}',flush=True)
 assert len(labels)==len(summaries)
 label_order=list(teacher.names)
 assert label_order==expected, f'Frozen model label order differs from Stage 10: {label_order}'
 keep=[c for c in ['article_id','article_url','story_group_id','title','summary','source_domain'] if c in summaries.columns]
 labeled=summaries[keep].copy()
 labeled['label']=[r['category'] for r in labels]
 labeled['label_id']=[r['cluster'] for r in labels]
 labeled['cluster_confidence']=[r['score'] for r in labels]
 labeled['passes_cluster_threshold']=[r['passes_threshold'] for r in labels]
 assert labeled.article_id.is_unique and labeled.label.notna().all()
 labeled.to_csv(assign_path,index=False)
 cluster_audit={'rows':len(labeled),'model_label_order':label_order,'model_sha256':model_sha,'summary_input_sha256':summary_sha,'assigned_counts':labeled.label.value_counts().to_dict(),'below_model_threshold':int((~labeled.passes_cluster_threshold).sum()),'output_sha256':sha256_file(assign_path)}
 manifest_path.write_text(json.dumps(cluster_audit,indent=2),encoding='utf-8')
display(pd.Series(cluster_audit,name='value').to_frame())
display(labeled.label.value_counts().rename_axis('category').to_frame('articles'))
# Hover contains each selected article's actual summary and model assignment.
from IPython.display import HTML
visualization_path=CLUSTER_OUT/'cluster_visualization.html'
if reuse and visualization_path.is_file():
 display(HTML(f'<p>Reused verified interactive chart: <a href="{visualization_path.as_uri()}" target="_blank">open cluster visualization</a>. Hover points to inspect summaries and assigned categories.</p>'))
 print('Interactive visualization reused:',visualization_path)
else:
 embedding_matrix=np.load(VECTORS/'embeddings.npy',mmap_mode='r')
 rng=np.random.default_rng(42);vis_idx=np.sort(rng.choice(len(labeled),min(5000,len(labeled)),replace=False))
 coords=PCA(n_components=2,random_state=42,svd_solver='randomized').fit_transform(np.asarray(embedding_matrix[vis_idx]))
 vis=labeled.iloc[vis_idx].copy();vis['PC1']=coords[:,0];vis['PC2']=coords[:,1]
 fig=px.scatter(vis,x='PC1',y='PC2',color='label',hover_name='article_id',
  hover_data={'summary':True,'label_id':True,'cluster_confidence':':.3f','source_domain':True,'PC1':False,'PC2':False},
  title=f'Summary embedding PCA: frozen categories (sample {len(vis):,}/{len(labeled):,})')
 fig.update_traces(marker={'size':5,'opacity':0.65})
 fig.update_layout(legend_title_text='Assigned category')
 fig.write_html(visualization_path,include_plotlyjs=True)
 print(visualization_path)
 print('Interactive visualization saved:',visualization_path)

# Assign each story group once with a category-conditioned stable hash.
# This approximates 80/10/10 per category and prevents any story group from
# moving across train, validation or test as later scrape batches are added.
import hashlib
names=expected
BATCH_SPLIT_ROOT=ROOT/'09_split_dataset/run'/RUN_NAME
BATCH_SPLIT=BATCH_SPLIT_ROOT/BATCH_ID;BATCH_SPLIT.mkdir(parents=True,exist_ok=True)
registry_path=BATCH_SPLIT_ROOT/'group_split_registry.csv'
registry={} if not registry_path.is_file() else dict(zip(pd.read_csv(registry_path,dtype=str).story_group_id,pd.read_csv(registry_path,dtype=str).split))
for group_id,rows in labeled.groupby('story_group_id',sort=True):
 if group_id not in registry:
  counts_by_label=rows.label.value_counts().reindex(sorted(names),fill_value=0)
  dominant_label=str(counts_by_label.idxmax())
  bucket=int(hashlib.sha256(f'limeox_additional_split_v1|{dominant_label}|{group_id}'.encode()).hexdigest()[:8],16)%100
  registry[group_id]='train' if bucket<80 else ('validation' if bucket<90 else 'test')
labeled['split']=labeled.story_group_id.map(registry)
registry_frame=pd.DataFrame([{'story_group_id':k,'split':v} for k,v in sorted(registry.items())])
registry_frame.to_csv(registry_path,index=False)
parts={name:labeled[labeled.split==name].copy() for name in ['train','validation','test']}
sets={name:set(frame.story_group_id) for name,frame in parts.items()}
assert sets['train'].isdisjoint(sets['validation']) and sets['train'].isdisjoint(sets['test']) and sets['validation'].isdisjoint(sets['test'])
for name,frame in parts.items():
 assert set(frame.label.unique())==set(names), f'{name} is missing one or more of the ten classes.'
ids={n:i for i,n in enumerate(names)}
for split_name,part in parts.items():
 out=part[['article_id','summary','story_group_id','label']].copy()
 out['label_id']=out.label.map(ids)
 out=out[['article_id','summary','label','label_id','story_group_id']]
 out.to_csv(BATCH_SPLIT/('val.csv' if split_name=='validation' else split_name+'.csv'),index=False)
counts=pd.DataFrame({k:v.label.value_counts().reindex(names,fill_value=0) for k,v in parts.items()}).astype(int)
counts.index.name='category';counts.to_csv(BATCH_SPLIT/'class_counts.csv')
counts.plot(kind='bar',figsize=(13,5));plt.ylabel('Articles');plt.title(f'{BATCH_ID}: class counts by category-conditioned story-group split');plt.tight_layout();plt.savefig(BATCH_SPLIT/'split_class_distribution.png',dpi=160);plt.close()
display(counts)
print({k:{'articles':len(v),'groups':v.story_group_id.nunique()} for k,v in parts.items()})

# Train on an expanding set of train/validation rows; test data remains excluded.
CUMULATIVE_SPLIT=BATCH_SPLIT_ROOT/f'cumulative_through_{BATCH_ID}'
CUMULATIVE_SPLIT.mkdir(parents=True,exist_ok=True)
for split_name in ['train','val','test']:
 frames=[]
 for batch_number in range(1,BATCH_NUMBER+1):
  p=BATCH_SPLIT_ROOT/f'batch_{batch_number:04d}'/f'{split_name}.csv'
  if p.is_file(): frames.append(pd.read_csv(p))
 if not frames: raise FileNotFoundError(f'No {split_name} rows in processed batch range 1..{BATCH_NUMBER}')
 combined=pd.concat(frames,ignore_index=True)
 if combined.article_id.duplicated().any(): raise ValueError(f'Duplicate article IDs in cumulative {split_name} split')
 combined.to_csv(CUMULATIVE_SPLIT/f'{split_name}.csv',index=False)
cumulative_counts=pd.DataFrame({split_name:pd.read_csv(CUMULATIVE_SPLIT/fn).label.value_counts().reindex(names,fill_value=0) for split_name,fn in [('train','train.csv'),('validation','val.csv'),('test','test.csv')]}).astype(int)
cumulative_counts.index.name='category';cumulative_counts.to_csv(CUMULATIVE_SPLIT/'class_counts.csv')
display(cumulative_counts)
print('Cumulative training input:',CUMULATIVE_SPLIT)

# Training is intentionally deferred until every batch has been processed and split.
# The project-root fresh_crawl.py runs one continuation
# on the combined training split, then performs the final held-out evaluation.
print('Per-batch training skipped. The fresh crawl script owns Step 10 and Step 11.')
