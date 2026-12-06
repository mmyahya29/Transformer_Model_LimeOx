# 10 · Train and use the six-class summary classifier

The selected model fine-tunes pretrained RoBERTa-base from a fresh six-output head. It reads up to 256 summary tokens, mean-pools the content-token vectors and applies a 256-unit dense layer, layer normalization, GELU, dropout (0.3) and six logits. Output IDs follow the Stage 07 order. The recorded Colab run used batches of 64, AdamW, label smoothing of 0.05 and unweighted cross-entropy. Validation macro-F1 selected epoch 5.

**Reproduce training.** Upload the Stage 09 `six_class_training_inputs.zip` to My Drive and run the [six-class Colab notebook](../cloud/six_class_training/six_class_training.ipynb) on a GPU. Its results archive contains the selected weights, tokenizer, optimizer checkpoint, histories and held-out report. The local hardware profile reads the same CSVs and writes its own artifacts:

```powershell
python -u 10_train_classifier/run/train.py --config 10_train_classifier/run/train_config.json
```

**Classify a summary.** Restore `best_six_class_model.pt` and its sibling `tokenizer/` from the Colab archive to `10_train_classifier/run/artifacts/six_class/`. The default predictor returns the six-class ID, name and probability. For a saved Stage 04 corpus replace `--summary` with `--parquet path/to/summarized.parquet`.

```powershell
python 10_train_classifier/run/predict.py --summary "Oil producers cut output as crude prices rose and refiners reported lower margins."
```

**Evaluate.** With the active split and checkpoint restored, run `python 10_train_classifier/run/evaluate.py`. The stage notebook displays saved results without launching training. Use an explicit historical checkpoint for ten-class inference.

## Why the classifier changed

The original ten-class model reached 89.49% test accuracy. Targeting minority classes with extra examples, alternate summaries and focal loss raised recall for some rare labels but produced too many false positives on fresh stories (69.48% accuracy). The all-real ten-class continuation recovered to 89.33% on that fresh test set. Mapping those same predictions to the six broader sections raised accuracy to 90.57%. This motivated a fresh classifier with six outputs.

The six-output model reached **91.26% test accuracy and 90.62% macro-F1** on 17,669 summaries. Validation peaked at 90.76% accuracy and 90.18% macro-F1 in the available history. Validation loss was lowest at epoch 2, while training accuracy rose to 97.81% by epoch 5. The larger training gap and 1,059 of 1,544 errors involving health/other identify where the model still struggles. The broader task cleared 90%; the different test partitions prevent attributing the entire gain to the head. These scores measure reproduction of the frozen cluster labels. [Epochs, class-wise results and three historical trials](10_train_classifier.ipynb)

[Stage findings](summary.md)
