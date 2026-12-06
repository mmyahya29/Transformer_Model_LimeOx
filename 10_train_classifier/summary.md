# Why the six-output checkpoint was selected

The original, targeted focal and all-real ten-class trials reached 89.49%, 69.48% and 89.33% test accuracy respectively. The latter two share a test cohort. Scoring the all-real predictions on six merged labels gave 90.57% on the same stories. The fresh six-output training run achieved 91.26% on a new 17,669-row test set and 90.62% macro-F1. Epoch 5 had the best validation macro-F1 in the supplied archive. The earlier rise in validation loss and the error concentration in health/other still warrant attention. The strongest controlled result is the improvement from relabeling identical predictions. Comparing the trained heads directly would require stories held out from both runs.

[Commands and artifacts](README.md) · [Saved notebook outputs](10_train_classifier.ipynb)
