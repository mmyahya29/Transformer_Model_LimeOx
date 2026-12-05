from pathlib import Path
import nbformat as n

b=n.v4.new_notebook()
b.metadata={"kernelspec":{"display_name":"Python 3","name":"python3","language":"python"},
            "kaggle":{"accelerator":"gpu","dataSources":[]}}
b.cells=[
n.v4.new_markdown_cell("""# Real article continuation on Kaggle

Paste the public Google Drive link to real_article_training_inputs.zip into DRIVE_FILE_URL in the setup cell. In Kaggle, enable Internet and select a GPU accelerator, then run all cells.

The notebook verifies archive hashes, continues the retained epoch-3 RoBERTa weights for one epoch using real articles from all categories, streams live logs, evaluates original validation during training, then reports fresh validation and fresh test metrics. Checkpoints and a reports ZIP are written to /kaggle/working/real_article_results/. Use Kaggle's notebook output or Save Version to download them. Outputs do not automatically upload to Drive."""),
n.v4.new_code_cell("""from pathlib import Path
import hashlib, json, shutil, subprocess, sys, zipfile, os, time, threading, queue
import torch
from google.colab import drive""".replace("from google.colab import drive","")),
n.v4.new_code_cell("""# Paste the public Google Drive file link here.
DRIVE_FILE_URL = "PASTE_PUBLIC_GOOGLE_DRIVE_FILE_LINK_HERE"
if "PASTE_PUBLIC_" in DRIVE_FILE_URL:
    raise ValueError("Set DRIVE_FILE_URL to the public Drive link for real_article_training_inputs.zip.")
subprocess.run([sys.executable,"-m","pip","install","--quiet","gdown","transformers==5.24.1","matplotlib","scikit-learn","pandas","filelock"],check=True)
import gdown
BASE=Path("/kaggle/working")
WORK=BASE/"real_article_continuation"
OUT=BASE/"real_article_results"
WORK.mkdir(exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
ARCHIVE=BASE/"real_article_training_inputs.zip"
if not ARCHIVE.is_file():
    result=gdown.download(url=DRIVE_FILE_URL,output=str(ARCHIVE),fuzzy=True,quiet=False)
    if not result or not ARCHIVE.is_file(): raise RuntimeError("Drive download failed. Check the public link and Internet setting.")
with zipfile.ZipFile(ARCHIVE) as z:
    MANIFEST=json.loads(z.read("manifest.json"))
    for name,meta in MANIFEST["files"].items():
        dest=(WORK/name).resolve()
        if not dest.is_relative_to(WORK): raise ValueError("Unsafe archive path")
        dest.parent.mkdir(parents=True,exist_ok=True)
        with z.open(name) as src,dest.open("wb") as dst: shutil.copyfileobj(src,dst)
        h=hashlib.sha256()
        with dest.open("rb") as f:
            for block in iter(lambda:f.read(1<<20),b""): h.update(block)
        if h.hexdigest()!=meta["sha256"]: raise ValueError(f"Checksum mismatch: {name}")
print("Verified article partitions:",MANIFEST["selection"]["partitions"])
print("GPU available:",torch.cuda.is_available())
if torch.cuda.is_available(): print(torch.cuda.get_device_name(0),round(torch.cuda.get_device_properties(0).total_memory/2**30,1),"GiB")
else: raise RuntimeError("Enable a GPU accelerator in Kaggle settings and rerun.")"""),
n.v4.new_code_cell("""import pandas as pd
from IPython.display import display
counts=pd.read_csv(WORK/"data/class_counts.csv",index_col="category")
display(counts)
shutil.copyfile(WORK/"data/val_original.csv",WORK/"data/val.csv")
cfg_data=json.loads((WORK/"runner/train_config.json").read_text())
gpu=torch.cuda.get_device_name(0).lower()
microbatch=8 if "t4" in gpu and torch.cuda.mem_get_info()[0] >= 12*2**30 else 4
cfg_data.update(split_dir=str(WORK/"data"),output_dir=str(OUT),initial_model_path=str(WORK/"baseline/epoch3.pt"),
    loss="cross_entropy",balance="none",class_weights=None,epochs=1,resume=True,evaluate_test=True,
    batch_size=microbatch,accumulation_steps=32//microbatch,max_length=256,mixed_precision=True,
    gradient_checkpointing=True,early_stopping=False,num_workers=2,save_every_steps=250,
    log_every_steps=10,accuracy_target=.95)
CONFIG=OUT/"run_config.json";CONFIG.write_text(json.dumps(cfg_data,indent=2))
print("Microbatch",microbatch,"effective batch",microbatch*cfg_data["accumulation_steps"])
print("One additional epoch from original epoch-3 weights. Output:",OUT)"""),
n.v4.new_code_cell("""def stream_live(command,cwd,log_path):
    messages=queue.Queue()
    with subprocess.Popen(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc, log_path.open("a",buffering=1) as log:
        def reader():
            for line in proc.stdout: messages.put(line)
            messages.put(None)
        threading.Thread(target=reader,daemon=True).start()
        while True:
            try: line=messages.get(timeout=30)
            except queue.Empty:
                print(time.strftime("[%H:%M:%S] trainer active"),flush=True);continue
            if line is None: break
            print(line,end="",flush=True);log.write(line)
        if proc.wait()!=0: raise RuntimeError(f"Training failed. Inspect {log_path}")
stream_live([sys.executable,"-u",str(WORK/"runner/train.py"),"--config",str(CONFIG)],WORK,OUT/"training_live.log")"""),
n.v4.new_markdown_cell("""## Fresh validation

The trainer selects a checkpoint using original validation. This cell reports on the separate fresh validation set."""),
n.v4.new_code_cell("""import sys
sys.path.insert(0,str(WORK/"runner"))
from train import RobertaSummaryClassifier, SummaryDataset, CLASS_NAMES
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,f1_score
ck=torch.load(OUT/"best_model.pt",map_location="cpu",weights_only=False)
model=RobertaSummaryClassifier(ck["model_name"],10,ck.get("dropout",.30),False,ck.get("head_width",256)).cuda()
model.load_state_dict(ck["model_state"]);model.eval()
tokenizer=AutoTokenizer.from_pretrained(WORK/"encoder",local_files_only=True)
frame=pd.read_csv(WORK/"data/val_fresh.csv")
ds=SummaryDataset(frame,tokenizer,256)
loader=DataLoader(ds,batch_size=32,collate_fn=ds.collate,num_workers=2,pin_memory=True)
ys=[];ps=[]
with torch.inference_mode():
 for batch in loader:
  batch={k:v.cuda(non_blocking=True) for k,v in batch.items()}
  with torch.autocast("cuda",dtype=torch.float16):
   logits=model(batch["input_ids"],batch["attention_mask"],batch["special_tokens_mask"])
  ys.extend(batch["labels"].cpu().numpy());ps.extend(logits.argmax(1).cpu().numpy())
report=classification_report(ys,ps,labels=range(10),target_names=CLASS_NAMES,output_dict=True,zero_division=0)
display(pd.DataFrame(report).T)
(OUT/"fresh_validation_report.json").write_text(json.dumps(report,indent=2))
pd.DataFrame(confusion_matrix(ys,ps,labels=range(10)),index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(OUT/"fresh_validation_confusion.csv")
print("Fresh validation accuracy",accuracy_score(ys,ps),"macro F1",f1_score(ys,ps,average="macro"))"""),
n.v4.new_code_cell("""history=pd.read_csv(OUT/"training_history.csv")
display(history)
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,4))
ax.plot(history.epoch,history.validation_accuracy,marker="o",label="Original validation accuracy")
ax.plot(history.epoch,history.validation_macro_f1,marker="o",label="Original validation macro-F1")
ax.axhline(.95,color="crimson",ls="--",label="95% target")
ax.set(xlabel="Continuation epoch",ylabel="Score",ylim=(0,1));ax.legend();fig.tight_layout()
fig.savefig(OUT/"validation_metrics.png",dpi=150);plt.show()"""),
n.v4.new_code_cell("""reports=BASE/"real_article_training_reports.zip"
with zipfile.ZipFile(reports,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for p in OUT.rglob("*"):
  if p.is_file() and p.suffix in {".json",".jsonl",".csv",".log",".png",".txt"}:
   z.write(p,p.relative_to(OUT).as_posix())
checkpoint=OUT/"resume_checkpoint.pt"
print("Reports:",reports,round(reports.stat().st_size/2**20,1),"MiB")
if checkpoint.exists(): print("Resume checkpoint:",checkpoint,round(checkpoint.stat().st_size/2**20,1),"MiB")
print("Use Kaggle Save Version, then download output artifacts.")""")
]
n.write(b,Path(__file__).with_name("real_article_continuation_kaggle.ipynb"))
