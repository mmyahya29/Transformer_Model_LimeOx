"""Join completed fresh-data batches into one file per pipeline stage."""
from pathlib import Path
import hashlib
import json
import csv
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
STAGES = {1:"01_collect",2:"02_clean",3:"03_nvidia_summarization",4:"04_publish_summaries",
          5:"05_explore_data",6:"06_embed_summaries",7:"07_fit_clusters",8:"08_name_clusters",
          9:"09_split_dataset"}
FRESH = "additional_100k"


def write_csv(frame, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False,lineterminator="\n")
    return {"path":str(path.relative_to(ROOT)),"rows":len(frame),
            "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    csv.field_size_limit(2**31-1)
    out={}
    collection=ROOT/STAGES[1]/"run"/FRESH/"english_additional.accepted.csv"
    with collection.open(encoding="utf-8-sig",newline="") as handle:
        out["01_collect"]= {"path":str(collection.relative_to(ROOT)),"rows":sum(1 for _ in csv.reader(handle))-1}

    clean_dir=ROOT/STAGES[2]/"run"/FRESH
    clean=pd.concat([pd.read_parquet(clean_dir/f"batch_{i:04d}"/"clean.parquet") for i in range(1,6)],ignore_index=True)
    if clean.article_id.duplicated().any(): raise ValueError("Duplicate IDs in concatenated clean data")
    out["02_clean"]=write_csv(clean,clean_dir/"cleaned_articles.csv")

    published=ROOT/STAGES[4]/"run"/FRESH
    summaries=pd.concat([pd.read_parquet(published/f"batch_{i:04d}"/"summarized.parquet") for i in range(1,6)],ignore_index=True)
    if summaries.article_id.duplicated().any(): raise ValueError("Duplicate IDs in published summaries")
    nim_assignments=summaries[["article_id","summary_model","summary_method","summary_prompt_version"]].copy()
    out["03_nvidia_summarization"]=write_csv(nim_assignments,ROOT/STAGES[3]/"run"/FRESH/"summarization_assignments.csv")
    out["04_publish_summaries"]=write_csv(summaries,published/"summarized_articles.csv")

    embed_root=ROOT/STAGES[6]/"run"/FRESH
    metadata=[]; matrices=[]
    for i in range(1,6):
        base=embed_root/f"batch_{i:04d}"/"vectors"
        metadata.append(pd.read_csv(base/"processed_data.csv"))
        matrices.append(np.load(base/"embeddings.npy",mmap_mode="r"))
    metadata=pd.concat(metadata,ignore_index=True)
    vectors=np.concatenate(matrices,axis=0)
    if metadata.article_id.duplicated().any() or len(metadata)!=len(vectors): raise ValueError("Embedding rows do not align")
    np.save(embed_root/"embeddings.npy",vectors)
    out["06_embed_summaries"]=write_csv(metadata,embed_root/"embedded_articles.csv")
    out["06_embed_summaries"]["vectors"]="additional_100k/embeddings.npy"
    out["06_embed_summaries"]["dimensions"]=list(vectors.shape)

    named=ROOT/STAGES[8]/"run"/FRESH
    labeled=pd.concat([pd.read_csv(named/f"batch_{i:04d}"/"cluster_labeled_articles.csv") for i in range(1,6)],ignore_index=True)
    if labeled.article_id.duplicated().any(): raise ValueError("Duplicate IDs in cluster-labeled batch join")
    out["08_name_clusters"]=write_csv(labeled,named/"cluster_labeled_articles.csv")

    splitroot=ROOT/STAGES[9]/"run"/FRESH
    merged=labeled[["article_id","summary","label","label_id","story_group_id"]].copy()
    registry=pd.read_csv(splitroot/"group_split_registry.csv",dtype={"story_group_id":str})
    if registry.story_group_id.duplicated().any(): raise ValueError("Story group appears more than once in split registry")
    merged=merged.merge(registry.rename(columns={"split":"source_split"}),on="story_group_id",how="left",validate="many_to_one")
    if merged.source_split.isna().any() or merged.article_id.duplicated().any():
        raise ValueError("Combined labeled articles have missing split assignments or duplicate IDs")
    if set(merged.source_split)!={"train","validation","test"}:
        raise ValueError("Combined split registry must include train, val, and test")
    out["09_split_dataset"]=write_csv(merged,splitroot/"combined_labeled_articles.csv")
    out["09_split_dataset"]["split_counts"]=merged.source_split.value_counts().to_dict()

    manifest={"batches_joined":5,"outputs":out}
    (splitroot/"consolidation_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()


