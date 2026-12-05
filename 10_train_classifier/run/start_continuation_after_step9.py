from __future__ import annotations
import hashlib, json, os, subprocess, time
from pathlib import Path
import pandas as pd
import msvcrt

ROOT=Path(__file__).resolve().parents[2]
PYTHON=ROOT/'.venv/Scripts/python.exe'
RUN_NAME=os.environ.get('NEWS_RUN_NAME','additional_100k')
SPLIT_ROOT=ROOT/'09_split_dataset/run'/RUN_NAME
FINAL_SPLIT=SPLIT_ROOT/'cumulative_through_batch_0005'
TRAIN=ROOT/'10_train_classifier/run'
BASE=TRAIN/'artifacts/weighted_sqrt/best_model.pt'
OUT=TRAIN/'artifacts'/RUN_NAME/'targeted_continuation'
CONFIG_SOURCE=TRAIN/'train_config.json'
STEP11=ROOT/'11_evaluate_report/run/stage.ipynb'
EVAL_OUT=ROOT/'11_evaluate_report/run'/RUN_NAME/'targeted_continuation'
LOG=OUT/'training_live.log'
PIPELINE_LOG=ROOT/'01_collect/run/additional_100k/continue_pipeline.log'
BATCH_IDS=[f'batch_{i:04d}' for i in range(1,6)]
REQUIRED=['train.csv','val.csv','test.csv']
LABELS={'market','health','sports','world','science','entertainment','politics','technology','energy','other'}

def sha256(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()

def emit(text):
 print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {text}',flush=True)

# Keep one owner from data preparation through final evaluation on Windows.
OUT.mkdir(parents=True, exist_ok=True)
owner=(OUT/'controller.lock').open('a+b')
owner.seek(0)
try:
 msvcrt.locking(owner.fileno(), msvcrt.LK_NBLCK, 1)
except OSError:
 raise SystemExit('The targeted continuation controller is already running.')

if not PYTHON.is_file() or not BASE.is_file() or not CONFIG_SOURCE.is_file():
 raise SystemExit('Project venv, retained checkpoint, or training config is missing.')


# Verify the retained selected checkpoint is the original epoch-3 model.
history_path=TRAIN/'artifacts/weighted_sqrt/training_history.csv'
metrics_path=TRAIN/'artifacts/weighted_sqrt/best_model_train_validation_metrics.json'
if not history_path.is_file() or not metrics_path.is_file():
 raise SystemExit('Cannot verify original checkpoint provenance.')
history=pd.read_csv(history_path)
epoch3=history.loc[history.epoch.eq(3)]
metrics=json.loads(metrics_path.read_text(encoding='utf-8'))
if len(epoch3)!=1 or abs(float(epoch3.iloc[0].validation_accuracy)-float(metrics['validation']['accuracy']))>1e-8:
 raise SystemExit('Retained checkpoint metrics do not match epoch 3 in the original history.')
emit('Verified original selected epoch-3 checkpoint.')

last_report=0
while True:
 ready=[]
 for batch in BATCH_IDS:
  split=SPLIT_ROOT/batch
  summary=ROOT/'04_publish_summaries/run'/RUN_NAME/batch/'summarized.parquet'
  ready.append(all((split/name).is_file() for name in REQUIRED) and summary.is_file())
 if all(ready) and all((FINAL_SPLIT/name).is_file() for name in REQUIRED):
  break
 if time.time()-last_report>=300:
  emit(f'Waiting for Step 9: {sum(ready)}/5 batches ready. No training process is active.')
  last_report=time.time()
 time.sleep(30)

# Build the identical selective training pool for live and notebook launches.
subprocess.run([str(PYTHON), str(SPLIT_ROOT.parent/'prepare_targeted_continuation.py'),
                '--run-name', RUN_NAME, '--batches', '5'], cwd=ROOT, check=True)
FINAL_SPLIT=SPLIT_ROOT/'targeted_through_batch_0005'
OUT.mkdir(parents=True,exist_ok=True)
frames={name:pd.read_csv(FINAL_SPLIT/name) for name in REQUIRED}
train=frames['train.csv']; val=frames['val.csv']; test=frames['test.csv']
for split_name,frame in [('train',train),('validation',val),('test',test)]:
 if not LABELS.issubset(set(frame.label.unique())):
  raise SystemExit(f'{split_name} split is missing one or more of the ten frozen labels.')
 if not frame.article_id.is_unique:
  raise SystemExit(f'{split_name} contains duplicate article IDs.')
 if frame.summary.fillna('').str.strip().eq('').any():
  raise SystemExit(f'{split_name} contains missing summaries.')
groups={name:set(frame.story_group_id.astype(str)) for name,frame in [('train',train),('validation',val),('test',test)]}
if not groups['train'].isdisjoint(groups['validation']) or not groups['train'].isdisjoint(groups['test']) or not groups['validation'].isdisjoint(groups['test']):
 raise SystemExit('Story-group leakage across final splits; training not started.')

config=json.loads(CONFIG_SOURCE.read_text(encoding='utf-8'))
config.update({'split_dir':str(FINAL_SPLIT),'output_dir':str(OUT),'resume':True,'epochs':3,
               'initial_model_path':str(BASE),'evaluate_test':False,'seed':42,'balance':'none','class_weights':None,'accuracy_target':0.96,
               'teacher_scores_path':None,'distillation_weight':0.0,'early_stopping':True})
config_path=OUT/'continuation_config.json'
config_path.write_text(json.dumps(config,indent=2),encoding='utf-8')
provenance={'run_name':RUN_NAME,'initial_checkpoint':str(BASE),'initial_checkpoint_sha256':sha256(BASE),
            'epoch3_validation_metrics':metrics['validation'],'train_rows':len(train),'validation_rows':len(val),
            'test_rows_reserved_for_step11':len(test),'split_sha256':{name:sha256(FINAL_SPLIT/name) for name in REQUIRED},
            'category_counts':{split:frame.label.value_counts().to_dict() for split,frame in frames.items()},
            'epochs_max':3,'early_stopping':True,'resume_enabled':True,'test_used_during_training':False}
provenance_path=OUT/'run_provenance.json'
if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
 raise SystemExit('Saved continuation inputs differ. Preserve this run and use a new output directory.')
provenance_path.write_text(json.dumps(provenance,indent=2),encoding='utf-8')

command=[str(PYTHON),'-u',str(TRAIN/'train.py'),'--config',str(config_path)]
emit(f'All batches are post-Step 9. Continuing from the verified epoch-3 checkpoint.')
emit(f'Train/validation/test rows: {len(train):,}/{len(val):,}/{len(test):,}. Training log: {LOG}')
with LOG.open('a',encoding='utf-8',buffering=1) as log:
 proc=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
 for line in proc.stdout: print(line,end='',flush=True);log.write(line)
 code=proc.wait()
if code: raise SystemExit(f'Training stopped with exit code {code}; resumable artifacts are in {OUT}.')
if not (OUT/'best_model.pt').is_file(): raise SystemExit('No selected checkpoint was produced.')
EVAL_OUT.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env['NEWS_RUN_NAME']=RUN_NAME
eval_command=[str(PYTHON),'-m','nbconvert','--to','notebook','--execute','--ExecutePreprocessor.timeout=-1',
              '--output','step_11_evaluation.ipynb','--output-dir',str(EVAL_OUT),str(STEP11)]
emit('Training complete; starting held-out Step 11 evaluation.')
with (EVAL_OUT/'evaluation_live.log').open('a',encoding='utf-8',buffering=1) as log:
 proc=subprocess.Popen(eval_command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
 for line in proc.stdout: print(line,end='',flush=True);log.write(line)
 code=proc.wait()
if code: raise SystemExit(f'Step 11 evaluation failed with exit code {code}.')
emit(f'Training and evaluation completed. Training artifacts: {OUT}; evaluation artifacts: {EVAL_OUT}')
