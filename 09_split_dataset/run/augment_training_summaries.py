"""Create conservative summary variants from training parents, preserving story identity."""
import hashlib
import re

import pandas as pd
import pyarrow.parquet as pq
import pysbd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

SEGMENT = pysbd.Segmenter(language="en", clean=False)
MAX_VARIANTS = 3
# Some legacy NIM sentences were cut at a word cap. Avoid copying obvious
# unfinished endings into new training examples.
DANGLING = re.compile(r"\b(?:up to|according to|such as|including the|the|an|of|and|with)\s*[.!?][\"”’']?(?:\s|$)", re.I)


def normalized(text):
    return re.sub(r"\W+", " ", text.casefold()).strip()


def sentences(text):
    return [" ".join(s.split()) for line in text.splitlines() if line.strip()
            for s in SEGMENT.segment(line) if s.strip()]


def terms(text):
    return set(normalized(text).split()).difference(ENGLISH_STOP_WORDS)


def variants(summary, body):
    parts = sentences(summary)
    if len(parts) not in (4, 5):
        return []
    if len(parts) == 5:
        # Retain the lead and four complete NVIDIA-generated sentences.
        return [("omit_detail", " ".join(parts[:i] + parts[i+1:]))
                for i in (4, 3, 2)]
    # Replace one supporting sentence with a complete sentence from the same
    # article, matched on content words. No generated facts or cut sentences.
    anchors = [terms(p) for p in parts]
    existing = {normalized(p) for p in parts}
    ranked = []
    details = []
    context = set.union(*anchors)
    for line in sentences(body[:6500]):
        if not 6 <= len(line.split()) <= 28 or line[-1] not in '.!?' or normalized(line) in existing:
            continue
        if re.search(r'https?://|subscribe|sign up|click here|all rights reserved', line, re.I):
            continue
        words = terms(line)
        overlaps = [len(words & a) / max(len(words | a), 1) for a in anchors]
        i = max(range(len(parts)), key=overlaps.__getitem__)
        # A fifth sentence may add a concrete detail supported by this article.
        # Require both shared topic words and information absent from the summary.
        if len(words & context) >= 3 and len(words - context) >= 3 and .16 <= overlaps[i] <= .55:
            details.append((-overlaps[i], line))
        if i and overlaps[i] >= .25 and len(words & anchors[i]) >= 3:
            ranked.append((-overlaps[i], i, line))
    result = []
    used = set()
    for _, i, line in sorted(ranked):
        if i not in used:
            result.append(("source_sentence", " ".join(parts[:i] + [line] + parts[i+1:])))
            used.add(i)
    for _, line in sorted(details):
        result.append(('add_source_detail', ' '.join(parts + [line])))
    return result


def augment(parents, deficits, held, used_summaries, clean_paths):
    from random import Random

    selected = parents[parents.label.isin(deficits[deficits.gt(0)].index)].copy()
    for key in ("article_id", "story_group_id", "url_normalized", "body_hash", "summary_key", "title_key"):
        selected = selected[~selected[key].isin(set(held[key].dropna()) - {""})]
    ids = set(selected.article_id)
    bodies = {}
    for path in clean_paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["article_id","body"]):
            for row in batch.to_pylist():
                aid = row["article_id"]
                if aid in ids and aid not in bodies:
                    bodies[aid] = row["body"] or ""
    own = selected.set_index("article_id")
    remaining = deficits.to_dict()
    options = {}
    order = sorted(ids)
    Random(42).shuffle(order)
    records = []
    # Visit distinct parents first so a handful of stories cannot fill a class.
    for number in range(MAX_VARIANTS):
        for aid in order:
            label = own.at[aid,"label"]
            if remaining[label] <= 0:
                continue
            if aid not in options:
                options[aid] = variants(own.at[aid,"summary"], bodies[aid])
            while options[aid]:
                method, summary = options[aid].pop(0)
                key = normalized(summary)
                if key in used_summaries or DANGLING.search(summary):
                    continue
                used_summaries.add(key)
                synthetic_id = "aug-" + hashlib.sha256((aid + "\n" + key).encode()).hexdigest()
                records.append(dict(article_id=synthetic_id, parent_article_id=aid, method=method,
                                    summary=summary, label=label,label_id=own.at[aid,"label_id"],
                                    story_group_id=own.at[aid,"story_group_id"]))
                remaining[label] -= 1
                break
    return pd.DataFrame(records, columns=["article_id","parent_article_id","method","summary","label","label_id","story_group_id"])
