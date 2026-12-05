from pathlib import Path
import difflib
import hashlib
import json
import nbformat as n

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1] / "10_train_classifier/run"
bundled_trainer = (HERE / "runner/train.py").read_text(encoding="utf-8")
batching_source = (HERE / "t4_batching.py").read_text(encoding="utf-8")
trainer = bundled_trainer.replace("from torch import nn", "from torch import nn\nfrom t4_batching import CachedSummaries, bucket_batches")
trainer = trainer.replace("seed_everything(args.seed)", "torch.set_num_threads(1)\n    seed_everything(args.seed)")
trainer = trainer.replace("datasets = {name: SummaryDataset(", "datasets = {name: CachedSummaries(")
trainer = trainer.replace("epoch_batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]",
                          'epoch_batches = bucket_batches(order, args.batch_size, datasets["train"].lengths, order_rng)')
trainer = trainer.replace("value.to(device)", "value.to(device, non_blocking=True)")
trainer_patch = "".join(difflib.unified_diff(
    bundled_trainer.splitlines(keepends=True), trainer.splitlines(keepends=True),
    fromfile="train.py", tofile="train.py"
))
trainer_sha = hashlib.sha256(trainer.encode()).hexdigest()
profile = json.loads((STAGE / "real_article_ce_epoch3.json").read_text())
for key in ("initial_model_path", "split_dir", "output_dir"):
    del profile[key]


b=n.v4.new_notebook()
b.metadata={"colab":{"name":"real_article_continuation.ipynb","provenance":[]},"kernelspec":{"display_name":"Python 3","name":"python3"}}
b.cells=[
n.v4.new_markdown_cell("""# Real article continuation from epoch 3 (T4 optimized)

Upload **real_article_training_inputs.zip** to **MyDrive/cloud/real_articles/**. Select a T4 GPU, then run all cells. This uses 99,019 real training articles, the original 6,167 validation articles, a separate fresh validation set of 6,262 articles, and 6,354 held-out fresh test articles.

Run five additional epochs from the saved epoch-3 RoBERTa classifier. The notebook benchmarks FP16 training updates on your GPU, groups summaries of similar length to reduce padding, and reuses tokenized inputs across epochs. It checks memory at 256 tokens before timing each candidate. One GPU batch makes one optimizer update. This changes the update count and can change accuracy compared with the local batch of 32.

Stop the previous Colab job before running all cells. This experiment saves its configuration, checkpoints and reports under `results/real_article_ce_t4_five_v3`. Run all again in the same Drive location to resume. The two-hour target includes 495,095 training article visits plus validation, checkpoint writes and evaluation."""),
n.v4.new_code_cell("""from pathlib import Path
import hashlib, json, shutil, zipfile, subprocess, sys, os, time
from google.colab import drive
drive.mount('/content/drive')
DRIVE=Path('/content/drive/MyDrive')
ARCHIVE=DRIVE/'cloud/real_articles/real_article_training_inputs.zip'
if not ARCHIVE.is_file():
    hits=list(DRIVE.rglob('real_article_training_inputs.zip'))
    if len(hits)!=1: raise FileNotFoundError(f'Upload the input ZIP. Found {hits}')
    ARCHIVE=hits[0]
WORK=Path('/content/real_article_continuation')
WORK.mkdir(exist_ok=True)
with zipfile.ZipFile(ARCHIVE) as z:
    manifest_bytes=z.read('manifest.json')
    if hashlib.sha256(manifest_bytes).hexdigest() != '2f097658051714a27ca72d10728d5c0fb4192d07a03c8d9b0c4ee621238843ba':
        raise ValueError('Use the real_article_training_inputs.zip built for this local continuation.')
    MANIFEST=json.loads(manifest_bytes)
    for name,meta in MANIFEST['files'].items():
        dest=(WORK/name).resolve()
        if not dest.is_relative_to(WORK): raise ValueError(name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with z.open(name) as src,dest.open('wb') as dst: shutil.copyfileobj(src,dst)
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=meta['sha256']: raise ValueError(f'Bad checksum: {name}')
OUT=ARCHIVE.parent/'results'/'real_article_ce_t4_five_v3'
OUT.mkdir(parents=True,exist_ok=True)
print('Verified partition sizes:',MANIFEST['selection']['partitions'])
print(subprocess.check_output(['nvidia-smi'],text=True))"""),
n.v4.new_code_cell("""# Install the batch preparation module beside the verified bundled trainer.
(WORK/'runner/t4_batching.py').write_text(""" + repr(batching_source) + """, encoding='utf-8')
trainer = WORK / 'runner/train.py'
expected_sha = """ + repr(trainer_sha) + """
changes = """ + repr(trainer_patch) + """
if hashlib.sha256(trainer.read_bytes()).hexdigest() != expected_sha:
    subprocess.run(['patch', '--batch', '--forward', '-p0'], input=changes,
                   text=True, cwd=trainer.parent, check=True)
if hashlib.sha256(trainer.read_bytes()).hexdigest() != expected_sha:
    raise RuntimeError('Colab trainer source checksum mismatch.')
print('Verified Colab trainer source.')"""),
n.v4.new_code_cell("""%pip install --disable-pip-version-check transformers==5.24.1 matplotlib scikit-learn pandas filelock"""),
n.v4.new_code_cell("""import pandas as pd, numpy as np, torch
from transformers import AutoTokenizer
from IPython.display import display
sys.path.insert(0, str(WORK/'runner'))
from train import RobertaSummaryClassifier
from t4_batching import CachedSummaries, calibrate

display(pd.read_csv(WORK/'data/class_counts.csv', index_col='category'))
if not torch.cuda.is_available():
    raise RuntimeError('Select a GPU runtime in Colab.')
print(torch.cuda.get_device_name(), flush=True)
torch.set_num_threads(1)
shutil.copyfile(WORK/'data/val_original.csv', WORK/'data/val.csv')
cfg = OUT/'run_config.json'
if cfg.exists():
    config = json.loads(cfg.read_text())
    print('Reusing the saved batch size for this experiment.')
else:
    config = """ + repr(profile) + """
    config.update(epochs=5, accumulation_steps=1, mixed_precision=True, gradient_checkpointing=False,
                  num_workers=0, save_every_steps=250, log_every_steps=10, early_stopping=False,
                  initial_model_path=str(WORK/'baseline/epoch3.pt'), split_dir=str(WORK/'data'), output_dir=str(OUT))
    train_rows = pd.read_csv(WORK/'data/train.csv', usecols=['summary','label_id'])
    sample = train_rows.sample(min(4096, len(train_rows)), random_state=config['seed'])
    tokenizer = AutoTokenizer.from_pretrained(WORK/'encoder', local_files_only=True)
    sample = CachedSummaries(sample, tokenizer, config['max_length'])
    torch.manual_seed(config['seed'])
    # Build the same architecture from the local config. Calibration is disposable.
    probe = RobertaSummaryClassifier(config['model_name'], 10, config['dropout'], False, config['head_width'])
    batch, rates = calibrate(probe, sample, config)
    del probe, sample
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    config['batch_size'] = batch
    visits = len(train_rows) * config['epochs']
    print(f'GPU benchmark estimate: {visits/rates[batch]/3600:.2f} hours of training compute. '
          f'Two hours requires {visits/7200:.1f} articles/s before validation and Drive writes.')
    del train_rows
    (OUT/'batch_benchmark.json').write_text(json.dumps(rates, indent=2))
    tmp = cfg.with_suffix('.tmp')
    tmp.write_text(json.dumps(config, indent=2))
    tmp.replace(cfg)
print(f"Five additional epochs from epoch 3. Batch {config['batch_size']}, one update per batch.", flush=True)"""),
n.v4.new_code_cell("""import queue, threading
def stream_live(cmd,cwd,log_path):
    q=queue.Queue()
    stop_monitor=threading.Event()
    with subprocess.Popen(cmd,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p, log_path.open('a',buffering=1) as log:
        def read():
            for line in p.stdout:q.put(line)
            q.put(None)
        def monitor_gpu():
            while not stop_monitor.wait(30):
                gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True)
                q.put('[GPU] util %, used/total MiB, power W: '+gpu.stdout.strip()+'\\n')
        threading.Thread(target=read,daemon=True).start()
        threading.Thread(target=monitor_gpu,daemon=True).start()
        while True:
            try: line=q.get(timeout=30)
            except queue.Empty:
                print(time.strftime('[%H:%M:%S] worker active'),flush=True);continue
            if line is None:break
            print(line,end='',flush=True);log.write(line)
        stop_monitor.set()
        if p.wait()!=0:raise RuntimeError(f'Trainer failed. Inspect {log_path}')
if (OUT/'training_config.json').exists() and (OUT/'test_metrics.json').exists():
    print('Completed run found. Reading its reports.')
else:
    stream_live([sys.executable,'-u',str(WORK/'runner/train.py'),'--config',str(cfg)],WORK,OUT/'training_live.log')"""),
n.v4.new_markdown_cell("""## Fresh validation report

The original validation partition selects checkpoints. This cell evaluates the selected checkpoint on the fresh validation articles separately."""),
n.v4.new_code_cell("""import sys
sys.path.insert(0,str(WORK/'runner'))
from train import RobertaSummaryClassifier, SummaryDataset, CLASS_NAMES
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,f1_score
ck=torch.load(OUT/'best_model.pt',map_location='cpu',weights_only=False)
model=RobertaSummaryClassifier(ck['model_name'],10,ck['dropout'],False,ck['head_width']).cuda()
model.load_state_dict(ck['model_state']);model.eval()
tokenizer=AutoTokenizer.from_pretrained(WORK/'encoder',local_files_only=True)
frame=pd.read_csv(WORK/'data/val_fresh.csv')
fresh_data=CachedSummaries(frame,tokenizer,config['max_length'])
loader=DataLoader(fresh_data,batch_size=config['batch_size'],collate_fn=fresh_data.collate,pin_memory=True)
ys=[];ps=[]
with torch.inference_mode():
 for batch in loader:
  batch={k:v.cuda(non_blocking=True) for k,v in batch.items()}
  with torch.autocast('cuda',dtype=torch.float16):
   logits=model(batch['input_ids'],batch['attention_mask'],batch['special_tokens_mask'])
  ys.extend(batch['labels'].cpu().numpy());ps.extend(logits.argmax(1).cpu().numpy())
report=classification_report(ys,ps,labels=range(10),target_names=CLASS_NAMES,output_dict=True,zero_division=0)
display(pd.DataFrame(report).T)
(OUT/'fresh_validation_report.json').write_text(json.dumps(report,indent=2))
pd.DataFrame(confusion_matrix(ys,ps,labels=range(10)),index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(OUT/'fresh_validation_confusion.csv')
print('Fresh validation accuracy',accuracy_score(ys,ps),'macro F1',f1_score(ys,ps,average='macro'))"""),
n.v4.new_code_cell("""hist=pd.read_csv(OUT/'training_history.csv')
display(hist)
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7,4))
ax.plot(hist.epoch,hist.validation_accuracy,marker='o',label='Original validation accuracy')
ax.plot(hist.epoch,hist.validation_macro_f1,marker='o',label='Original validation macro-F1')
ax.axhline(.95,ls='--',color='red',label='95% target')
ax.set(xlabel='Continuation epoch',ylabel='Score',ylim=(0,1));ax.legend();fig.tight_layout()
fig.savefig(OUT/'validation_metrics.png',dpi=150);plt.show()"""),
n.v4.new_code_cell("""bundle=OUT.parent/(OUT.name+'_reports.zip')
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for p in OUT.rglob('*'):
  if p.is_file() and p.suffix in {'.json','.jsonl','.csv','.log','.png','.txt'}:
   z.write(p,p.relative_to(OUT).as_posix())
print(bundle,round(bundle.stat().st_size/2**20,1),'MiB')""")
]
n.write(b,Path(__file__).with_name("real_article_continuation.ipynb"))
