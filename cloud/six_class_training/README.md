# Six-class training experiment

## What it does

This experiment combines the four existing source partitions into one corpus, consolidates the ten existing labels to six, creates a new story-group-safe 70/15/15 train/validation/test split, and trains a fresh RoBERTa classifier in Google Colab. The encoder starts from pretrained `roberta-base`; the project’s old fine-tuned classifier checkpoint is not loaded.

## Label merge

| Existing label | Six-class label |
| --- | --- |
| market, energy | market_energy |
| health, other | health_other |
| sports | sports |
| politics, world | politics_world |
| technology, science | technology_science |
| entertainment | entertainment |

The merge aims to combine semantically related labels and increase support for low-count labels. It is a hypothesis to evaluate, not proof that the new categories are editorially correct.

## Run in Colab

1. Upload `six_class_training_inputs.zip` to the root of Google Drive.
2. Open `six_class_training.ipynb` in Colab and select a T4 GPU runtime.
3. Run all cells. The notebook verifies CSV checksums and row counts, probes GPU batch capacity, prints live progress, saves checkpoints and metrics to `MyDrive/six_class_roberta_run/`, and creates `six_class_results.zip`.
4. Download that results archive for review. The archive includes the model checkpoint, per-class metrics, confusion matrix, training history, and progress log.

The generated archive and article CSVs are private data artifacts and are excluded from Git.

## Data and historical results

The bundle contains 117,802 summaries: 99,019 from the old training partition, 6,167 from old validation, 6,262 from fresh validation, and 6,354 from fresh test. Those sources are recombined before making the new split. The resulting partitions are 82,463 train, 17,670 validation, and 17,669 test. Story groups do not cross partitions. The requested 75/15/15 percentages total 105%; this experiment uses a valid 70/15/15 split.

Post-hoc merging of the old Stage 07 cluster test results gives 83.73% accuracy and 0.8234 macro-F1 on 6,214 examples. This is a relabeling/aggregation of old cluster predictions, not a new clustering fit. The old supervised RoBERTa results, similarly mapped, were 90.77% accuracy and 0.8996 macro-F1; the prior Colab continuation report was 90.57% accuracy and 0.8984 macro-F1. These historical test sets differ, so they are reference points rather than a controlled head-to-head comparison. The new split and fresh model in the notebook provide the experiment to judge this six-class formulation.

The active stage 09 entry point now rebuilds the input ZIP. The selected Colab checkpoint, five recorded epochs, held-out curves and per-class results are documented in the [stage 10 guide](../../10_train_classifier/README.md).
