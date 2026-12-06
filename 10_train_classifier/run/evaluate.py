"""Evaluate the selected checkpoint against its held-out story groups."""
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from transformers import AutoTokenizer
from IPython.display import display

ROOT=next(p for p in (Path.cwd().resolve(),*Path.cwd().resolve().parents) if (p/'IMPLEMENTATION_PLAN.md').is_file())
TRAIN=ROOT/'10_train_classifier/run'
RUN_NAME=__import__('os').environ.get('NEWS_RUN_NAME','six_class')
TRAIN_ARTIFACTS=TRAIN/'artifacts'/RUN_NAME
SPLIT_ROOT=ROOT/'09_split_dataset/run'/RUN_NAME
OUT=ROOT/'10_train_classifier/run/evaluation'/RUN_NAME
OUT.mkdir(parents=True,exist_ok=True)
profile = TRAIN_ARTIFACTS / 'training_config.json'
if RUN_NAME == 'six_class':
    MODEL_DIR = TRAIN_ARTIFACTS
    completed = [MODEL_DIR]
    model_checkpoint = MODEL_DIR / 'best_six_class_model.pt'
    train = pd.read_csv(SPLIT_ROOT / 'train.csv')
    test = pd.read_csv(SPLIT_ROOT / 'test.csv')
    batch_ids = []
elif profile.is_file():
    config = json.loads(profile.read_text(encoding='utf-8'))
    split_dir = Path(config['split_dir'])
    if not split_dir.is_dir() and RUN_NAME in ('real_article_ce_epoch3', 'weighted_sqrt'):
        # Copied artifacts can retain an absolute path from the training machine.
        config_path = TRAIN / ('real_article_ce_epoch3.json' if RUN_NAME == 'real_article_ce_epoch3' else 'ten_class_baseline.json')
        split_dir = ROOT / json.loads(config_path.read_text(encoding='utf-8'))['split_dir']
    MODEL_DIR = TRAIN_ARTIFACTS
    completed = [MODEL_DIR]
    model_checkpoint = MODEL_DIR / 'best_model.pt'
    train = pd.read_csv(split_dir / 'train.csv')
    test = pd.read_csv(split_dir / 'test.csv')
    batch_ids = []
else:
    EXPECTED_BATCH_COUNT=5
    batch_ids=sorted((p.name for p in SPLIT_ROOT.glob('batch_*') if p.is_dir()),key=lambda n:int(n.split('_')[-1]))
    assert len(batch_ids)==EXPECTED_BATCH_COUNT, f'Expected split artifacts for {EXPECTED_BATCH_COUNT} batches; found {len(batch_ids)}.'
    MODEL_DIR=TRAIN_ARTIFACTS/'final_continuation'
    targeted = TRAIN_ARTIFACTS/'targeted_continuation'
    if (targeted/'best_model.pt').is_file():
        MODEL_DIR = targeted
        completed = [MODEL_DIR]
        model_checkpoint = MODEL_DIR/'best_model.pt'
        split_dir = SPLIT_ROOT/'targeted_through_batch_0005'
        train = pd.read_csv(split_dir/'train.csv')
        test = pd.read_csv(split_dir/'test.csv')
        OUT = OUT/'targeted_continuation'
        OUT.mkdir(parents=True, exist_ok=True)
    else:
        if (MODEL_DIR/'best_model.pt').is_file():
         completed=[MODEL_DIR]
        else:
         batch_dirs=sorted((p for p in TRAIN_ARTIFACTS.glob('batch_*') if p.is_dir()),key=lambda p:int(p.name.split('_')[-1]))
         completed=[p for p in batch_dirs if (p/'best_model.pt').is_file() and (p/'best_model_train_validation_metrics.json').is_file()]
         assert len(completed)==EXPECTED_BATCH_COUNT, f'No final continuation checkpoint and found {len(completed)} of {EXPECTED_BATCH_COUNT} legacy per-batch checkpoints.'
         MODEL_DIR=completed[-1]
        model_checkpoint=MODEL_DIR/'best_model.pt'
        assert model_checkpoint.is_file(), f'Final model checkpoint missing: {model_checkpoint}'
        print('Final checkpoint:',model_checkpoint)
        print('Evaluated split batches:',batch_ids)

        test_frames=[];train_frames=[]
        for batch in batch_ids:
         split_dir=SPLIT_ROOT/batch
         test_path=split_dir/'test.csv'; train_path=split_dir/'train.csv'
         assert test_path.is_file() and train_path.is_file(), f'Missing split files for {batch}'
         test_frames.append(pd.read_csv(test_path));train_frames.append(pd.read_csv(train_path))
        test=pd.concat(test_frames,ignore_index=True)
        train=pd.concat(train_frames,ignore_index=True)
assert test.article_id.is_unique, 'Duplicate article IDs in final held-out test set.'
assert train.article_id.is_unique, 'Duplicate article IDs in accumulated training partitions.'
assert set(test.story_group_id).isdisjoint(set(train.story_group_id)), 'Story-group leakage into final test set.'
assert test.summary.fillna('').str.strip().ne('').all()
print(f'Aggregate test rows: {len(test):,}; story groups: {test.story_group_id.nunique():,}')

sys.path.insert(0,str(TRAIN))
from train import CLASS_NAMES, RobertaSummaryClassifier, SummaryDataset, evaluate
checkpoint=torch.load(model_checkpoint,map_location='cpu',weights_only=False)
names=checkpoint.get('labels') or checkpoint['class_names']
assert test.label_id.map(dict(enumerate(names))).eq(test.label).all(), 'Test label IDs disagree with checkpoint'
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer=AutoTokenizer.from_pretrained(MODEL_DIR/'tokenizer')
model=RobertaSummaryClassifier(checkpoint['model_name'],len(names),checkpoint.get('dropout', 0.30),False,checkpoint.get('head_width', 256))
model.load_state_dict(checkpoint['model_state']);model.to(device)
dataset=SummaryDataset(test,tokenizer,checkpoint['max_length'],'summary')
loader=DataLoader(dataset,batch_size=1 if device.type=='cuda' else 4,shuffle=False,num_workers=0,
                  pin_memory=device.type=='cuda',collate_fn=dataset.collate)
weights=checkpoint.get('class_weights')
criterion=nn.CrossEntropyLoss(label_smoothing=.05 if RUN_NAME=='six_class' else 0.,weight=torch.tensor(weights,dtype=torch.float32,device=device) if weights is not None else None)
result=evaluate(model,loader,device,criterion,len(names))
y_true=result['labels'];y_pred=result['predictions']
report=classification_report(y_true,y_pred,labels=list(range(len(names))),target_names=names,
                             output_dict=True,zero_division=0)
metrics={'checkpoint':str(model_checkpoint),'batches':batch_ids,'test_rows':len(test),
         'test_story_groups':int(test.story_group_id.nunique()),'loss':result['loss'],
         'accuracy':float(accuracy_score(y_true,y_pred)),
         'macro_precision':float(precision_score(y_true,y_pred,average='macro',zero_division=0)),
         'macro_recall':float(recall_score(y_true,y_pred,average='macro',zero_division=0)),
         'macro_f1':float(f1_score(y_true,y_pred,average='macro',zero_division=0)),
         'weighted_f1':float(f1_score(y_true,y_pred,average='weighted',zero_division=0)),
         'label_source':'frozen Stage 07 cluster model; pseudo-label agreement only'}
per_class=pd.DataFrame([{'category':name,'class_accuracy_recall':report[name]['recall'],
                         'precision':report[name]['precision'],'recall':report[name]['recall'],
                         'f1':report[name]['f1-score'],'support':report[name]['support']} for name in names])
cm=confusion_matrix(y_true,y_pred,labels=list(range(len(names))))
cm_frame=pd.DataFrame(cm,index=names,columns=names).rename_axis('reference')
(OUT/'final_test_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
(OUT/'final_test_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
per_class.to_csv(OUT/'final_classwise_metrics.csv',index=False)
cm_frame.to_csv(OUT/'final_confusion_matrix.csv')
predictions=test[['article_id','story_group_id','label']].copy()
predictions['predicted_label']=[names[int(i)] for i in y_pred]
predictions.to_csv(OUT/'final_test_predictions.csv',index=False)

display(pd.Series(metrics,name='value').to_frame())
display(per_class.round(4))
display(cm_frame)
fig,axes=plt.subplots(1,2,figsize=(17,6))
axes[0].bar(per_class.category,per_class.class_accuracy_recall,color='#416f9f')
axes[0].set(title='Held-out class accuracy (recall)',ylabel='Recall',ylim=(0,1));axes[0].tick_params(axis='x',rotation=45)
im=axes[1].imshow(cm,aspect='auto',cmap='Blues');axes[1].set_xticks(range(len(names)),names,rotation=45,ha='right');axes[1].set_yticks(range(len(names)),names)
axes[1].set(xlabel='Predicted category',ylabel='Reference cluster label',title='Final test confusion matrix')
fig.colorbar(im,ax=axes[1],label='Articles');fig.tight_layout();fig.savefig(OUT/'final_test_classwise_and_confusion.png',dpi=180);plt.close()

history=[]
for batch in completed:
 p=batch/'training_history.csv'
 if p.is_file():
  h=pd.read_csv(p);h['batch_id']=batch.name;history.append(h)
if history:
 hist=pd.concat(history,ignore_index=True);hist.to_csv(OUT/'batch_training_history.csv',index=False)
 display(hist[['batch_id','epoch','train_loss','train_accuracy','validation_loss','validation_accuracy','validation_macro_f1']])
