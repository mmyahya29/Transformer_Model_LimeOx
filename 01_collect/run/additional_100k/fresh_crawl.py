"""Collect five new English batches and prepare the continuation dataset."""
from pathlib import Path
from datetime import datetime
import json, os, subprocess, sys, hashlib
import pandas as pd
STOP_BEFORE_TRAINING=True  # Default endpoint: combined corpus, split files and training-only balancing.
ROOT=next(p for p in (Path.cwd().resolve(),*Path.cwd().resolve().parents) if (p/'IMPLEMENTATION_PLAN.md').is_file())
PYTHON=ROOT/'.venv/Scripts/python.exe'
SCRAPER=ROOT/'.venv/Scripts/supescrapper.exe'
assert PYTHON.is_file() and SCRAPER.is_file()
# Ask once in the interactive master notebook when no key is configured.
# The environment then propagates to every batch notebook and summarizer child process.
if not os.environ.get('NVIDIA_API_KEY') and not (ROOT/'03_nvidia_summarization/NVIDIA_API.env').is_file():
 import getpass
 os.environ['NVIDIA_API_KEY']=getpass.getpass('NVIDIA API key (input is hidden): ')
RUN_NAME='fresh_100k_'+datetime.now().strftime('%Y%m%d_%H%M%S')
RUN_DIR=ROOT/'01_collect/run/additional_100k/reproductions'/RUN_NAME
RUN_DIR.mkdir(parents=True,exist_ok=False)
BATCH_DIR=RUN_DIR/'batches'
COLLECTED=RUN_DIR/'english.accepted.csv'
LOG=RUN_DIR/'scrape.log'
TARGET=100_000
SOURCES=ROOT/'01_collect/run/input/news_sources.txt'
print('Run name:',RUN_NAME)
print('Target accepted English articles:',f'{TARGET:,}')
print('Source list SHA-256:',hashlib.file_digest(SOURCES.open('rb'),'sha256').hexdigest())

command=[str(SCRAPER),'--pipeline','--sources-file',str(SOURCES),'--pipeline-target',str(TARGET),'--pipeline-wall-clock','0','--pipeline-scrape-concurrency','45','--pipeline-discovery-deadline','600','--pipeline-per-domain','20000','--pipeline-out-states','ok','--pipeline-db',str(RUN_DIR/'scrape_ledger.db'),'--pipeline-index-db',str(RUN_DIR/'discovery_index.db'),'-o',str(COLLECTED)]
with LOG.open('w',encoding='utf-8',buffering=1) as log:
 process=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
 for line in process.stdout:
  print(line,end='',flush=True);log.write(line)
 result=process.wait()
if result: raise subprocess.CalledProcessError(result,command)
rows=sum(len(frame) for frame in pd.read_csv(COLLECTED,chunksize=5000))
assert rows==TARGET, f'Expected {TARGET:,} accepted rows, received {rows:,}'
manifest={'accepted_rows':rows,'target':TARGET,'csv_sha256':hashlib.file_digest(COLLECTED.open('rb'),'sha256').hexdigest(),'sources_sha256':hashlib.file_digest(SOURCES.open('rb'),'sha256').hexdigest(),'scraper_commit':subprocess.check_output(['git','-C',str(ROOT/'01_collect/run/supescrapper'),'rev-parse','HEAD'],text=True).strip(),'command':command}
(RUN_DIR/'collection_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Verified accepted English rows:',rows)

exporter=ROOT/'01_collect/run/additional_100k/export_batch.py'
for number in range(1,6):
 batch_id=f'batch_{number:04d}'
 command=[str(PYTHON),str(exporter),'--batch-id',batch_id,'--batch-size','20000','--ledger',str(RUN_DIR/'scrape_ledger.db'),'--batch-dir',str(BATCH_DIR)]
 subprocess.run(command,cwd=ROOT,check=True)
entries = []
for path in sorted(BATCH_DIR.glob('batch_*.manifest.json')):
    batch = json.loads(path.read_text(encoding='utf-8'))
    entries.append({'file': f"batches/{batch['batch_id']}.csv", 'rows': batch['rows'], 'sha256': batch['csv_sha256']})
assert len(entries) == 5 and sum(row['rows'] for row in entries) == TARGET
(RUN_DIR/'accepted_snapshot.json').write_text(json.dumps({'batches': entries}, indent=2), encoding='utf-8')
print('Five disjoint immutable batches exported from the 100K snapshot.')

batch_script=ROOT/'01_collect/run/additional_100k/process_batch.py'
stop_before_training=STOP_BEFORE_TRAINING
for number in range(1,6):
 batch_id=f'batch_{number:04d}'
 env=os.environ.copy()
 env.update({'NEWS_BATCH_ID':batch_id,'NEWS_BATCH_DIR':str(RUN_DIR),'NEWS_RUN_NAME':RUN_NAME})
 env['NEWS_POOL_BEFORE_SPLIT']='1'
 env['NEWS_STOP_BEFORE_TRAINING']='1'  # Build all batch splits before the single final training run.
 command=[str(PYTHON),'-u',str(batch_script)]
 print(f'Running {batch_id} through pipeline stages. Training stop mode={stop_before_training}',flush=True)
 subprocess.run(command,cwd=ROOT,env=env,check=True)

# Freeze the cohort before splitting. Keep new runs independent of the assessment snapshot.
parts = [ROOT/'06_embed_summaries/run'/RUN_NAME/f'batch_{i:04d}'/'vectors'/'summaries_for_clustering.csv'
         for i in range(1, 6)]
pool = RUN_DIR/'summaries_for_clustering.csv'
pd.concat([pd.read_csv(path) for path in parts], ignore_index=True).to_csv(pool, index=False)
clusters = ROOT/'07_fit_clusters/run'/RUN_NAME
names = ROOT/'08_name_clusters/run'/RUN_NAME
split = ROOT/'09_split_dataset/run'/RUN_NAME
def run_stage(script, *args):
    subprocess.run([str(PYTHON), str(ROOT/script), *map(str,args)], cwd=ROOT, check=True)
run_stage('07_fit_clusters/run/main.py', '--input', pool, '--output-dir', clusters)
run_stage('08_name_clusters/run/name_clusters.py', '--input', clusters/'cluster_ids.csv', '--output-dir', names)
run_stage('09_split_dataset/run/build_splits.py', '--assignments', names/'article_assignments.csv', '--output-dir', split)
print('Six-category Colab bundle:', split/'six_class_training_inputs.zip')
if not stop_before_training:
    run_stage('10_train_classifier/run/train.py', '--split-dir', split, '--output-dir',
              ROOT/'10_train_classifier/run/artifacts'/RUN_NAME)
