"""Build category evidence from the words and phrases in a summary.
The supervised term vectors encode smoothed class log odds. Training rows
receive out-of-fold evidence. New summaries use the full training vocabulary.
"""
import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedKFold


def vectorizer(vocab=None):
    return CountVectorizer(ngram_range=(1,2), binary=True, min_df=3, max_features=100000,
                           strip_accents="unicode", vocabulary=vocab, dtype=np.float32)


def term_vectors(matrix, target, rows):
    hits = np.asarray(matrix[rows].T @ np.eye(10, dtype=np.float32)[target[rows]])
    totals = np.bincount(target[rows], minlength=10)
    prior = totals / len(rows)
    freq = hits.sum(axis=1, keepdims=True)
    posterior = (hits + 4 * prior) / (freq + 4)
    return np.log(posterior / (1 - posterior)) - np.log(prior / (1 - prior))


def pool(matrix, table):
    table = np.asarray(table, dtype=np.float32)
    lengths = np.maximum(matrix.getnnz(axis=1)[:, None], 1)
    # Separate common weak cues from a few highly category-specific phrases.
    parts = [(matrix @ table) / lengths, np.sqrt(matrix @ np.maximum(table,0)**2 / lengths),
             np.power(matrix @ np.maximum(table,0)**4 / lengths, .25)]
    return np.concatenate(parts,axis=1).astype(np.float32)


def fit_cues(texts, target, train):
    cv = vectorizer().fit(texts.iloc[train])
    matrix = cv.transform(texts)
    table = term_vectors(matrix, target, train)
    full = pool(matrix,table)
    training = full.copy()
    folds = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    for origin, hold in folds.split(train,target[train]):
        ref, query = train[origin], train[hold]
        training[query] = pool(matrix[query],term_vectors(matrix,target,ref))
    mean = training[train].mean(axis=0)
    scale = np.maximum(training[train].std(axis=0),.001)
    state = dict(vocabulary={k:int(v) for k,v in cv.vocabulary_.items()}, table=torch.from_numpy(table.astype(np.float32)),
                 mean=torch.from_numpy(mean),scale=torch.from_numpy(scale))
    return state, torch.from_numpy((training-mean)/scale), torch.from_numpy((full-mean)/scale)


def encode_cues(texts, state):
    matrix = vectorizer(state["vocabulary"]).transform(texts)
    raw = torch.from_numpy(pool(matrix,state["table"].numpy()))
    return (raw-state["mean"])/state["scale"]


def combine(features, mode, cues=None):
    parts = [value for idx,value in zip(("minilm","bge"),features) if mode in (idx,"both")]
    if cues is not None:
        parts.append(.11*cues)
    return torch.cat(parts, dim=1)
