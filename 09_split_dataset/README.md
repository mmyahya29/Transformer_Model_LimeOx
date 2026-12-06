# 09 · Split the six categories by story group

Run `python 09_split_dataset/run/build_splits.py` from the repository root after Stage 08. The default reads `08_name_clusters/run/six_class/article_assignments.csv` and writes `run/six_class/train.csv`, `val.csv`, `test.csv`, class counts, a checksum manifest and `six_class_training_inputs.zip` for Colab.

The six-class experiment pools 99,019 previously eligible training rows, 6,167 original validation rows, 6,262 fresh validation rows and 6,354 fresh test rows. The 117,802 rows receive **fresh membership**. Within each merged category the seeded allocator (42) keeps a story group together and targets 70/15/15. The resulting sets have **82,463 / 17,670 / 17,669** articles. Each contains all six labels. The original ten-class holdout scores therefore describe different stories. The six-class training ran on real summaries at their observed frequencies, without augmentation or class weights.

[Split counts per category](09_split_dataset.ipynb)

[Stage findings](summary.md)
