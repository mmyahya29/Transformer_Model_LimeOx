# 07 · Assign six news categories

Stage 07 gives every summary one public cluster ID. The frozen teacher embeds the summary with BGE, uses nearby training summaries and scores ten supervised category prototypes. The winner determines its parent in the six-category map. This is the assignment rule used to label the successful six-class training run. No new six-centroid fit was used.

| ID | Published category | Winning original prototype |
|---:|---|---|
| 0 | market_energy | market, energy |
| 1 | health_other | health, other |
| 2 | sports | sports |
| 3 | politics_world | politics, world |
| 4 | technology_science | technology, science |
| 5 | entertainment | entertainment |

K-means split broad sections into subtopics, and the HDBSCAN diagnostic marked 83.57% of its sample as noise. Supervised prototypes gave full coverage, but the ten-way teacher reached 80.88% agreement and 0.7320 macro-F1 on 6,214 held-out AI references. Merging both sides of the same predictions improved agreement to 83.73% and macro-F1 to 0.8234. Dropping weak classes would have excluded their articles. The merge keeps all of them and preserves the fine assignment in `source_label`.

World and politics often cover the same government decisions. Energy and market overlap in reporting on oil, prices and companies. Technology and science share research coverage. Health and other form the least specific group. Its broad boundary is a known cost of the merge.

Run from the project root. For the recorded experiment, restore the four frozen teacher-labeled partitions in `09_split_dataset/run/additional_100k/real_through_batch_0005/` and replay their assignments:

```powershell
python 07_fit_clusters/run/main.py
```

For a new corpus, supply a CSV with `article_id,story_group_id,summary` and restore the fine teacher weights and encoders under `run/category_prototypes/`. This command publishes the new corpus to the same active stage location:

```powershell
python 07_fit_clusters/run/main.py --input summaries.csv
```

Output: `run/six_class/cluster_ids.csv`. For a standalone prediction use `python 07_fit_clusters/run/category_prototypes/predict.py --summary "Oil prices rose after a production cut."`. Its score and review threshold refer to the winning fine prototype. The public ID refers to the merged category. [Results notebook](07_fit_clusters.ipynb) · [Earlier merge experiments](cluster_merge_analysis.ipynb)

[Stage findings](summary.md)

## Rebuild the teacher on the original labeled corpus

With both stage 06 matrices and their indexes restored, the command below fits the fine prototypes, bundles the encoders, refreshes the audit and applies the public mapping to the stage 04 CSV. This command replaces the local fitted teacher. To replay the selected model exactly, restore its saved weights and encoders.

```powershell
python 07_fit_clusters/run/main.py --refit-teacher --input 04_publish_summaries/run/summarized_data.csv
```
