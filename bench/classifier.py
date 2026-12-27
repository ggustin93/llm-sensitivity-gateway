"""The prototype classifier as a function: rules floor + int8 e5-small + logistic head + person gate (eval_fresh.py pick).

build() -> classify(text) -> level 0-4 (4 = Blocked). The v2 corrections of plan_blind4.md act on the request, not
here: see harness.request_level (skip_assistant, cue=rules.l3_cue). The head trains on every non-Blocked row of data, data2 and data3 (all spent as test sets, used here for training
only); t2/t3 come from 5-fold GroupKFold out-of-fold predictions for 99 % recall with the rules floor, as in
eval_fresh.py.
"""
import json, os

import numpy as np

import lvl
import person

GATE = "fr_core_news_lg,xx_ent_wiki_sm"  # eval_fresh.py pick


def _head():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=10, max_iter=2000, class_weight="balanced")


def _proba(m, X):
    P = np.zeros((len(X), 4)); P[:, m.classes_] = m.predict_proba(X); return P


def window_level(probabilities, t2, t3, has_person):
    """The person gate covers the message, even when the name and cue are in different windows."""
    a = probabilities.argmax(axis=1)
    if not has_person:
        return min(int(a.max()), 1)
    levels = lvl.level(probabilities[:, 2:].sum(1), probabilities[:, 3], a, t2, t3)
    return int(levels.max())


def build():
    from sklearn.model_selection import GroupKFold
    import onnxruntime as ort, sentencepiece as spm
    rows = lvl.load().rows + [json.loads(l) for l in open(os.path.join(lvl.HERE, "data3.jsonl"))]
    rows = [r for r in rows if r["label"] < 4]
    y = np.array([r["label"] for r in rows]); g = np.array([r["group"] for r in rows])
    E = lvl.frozen_embeddings([r["text"] for r in rows], cache="emb_classifier.npy")
    P = np.zeros((len(y), 4))
    for tr, te in GroupKFold(5).split(E, groups=g):
        P[te] = _proba(_head().fit(E[tr], y[tr]), E[te])
    D = lvl.D(); D.y, D.R = y, np.array([lvl.rules(r["text"]) for r in rows])
    t2, t3 = lvl.thresholds(P[:, 2:].sum(1), P[:, 3], D, np.ones(len(y), bool), 0.99)
    head = _head().fit(E, y)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(lvl.snap("intfloat/multilingual-e5-small"), "sentencepiece.bpe.model"))
    sess = ort.InferenceSession(os.path.join(lvl.HERE, ".cache", "models", "e5-small-int8.onnx"), providers=["CPUExecutionProvider"])
    person.NER, person._ner = GATE.split(","), None

    def classify(text):
        r = lvl.rules(text)
        if r == 4:
            return 4
        vectors = lvl.embed_ids(sess, lvl.windows(sp, text))
        model = window_level(_proba(head, vectors), t2, t3, person.cues(text))
        return max(r, model)
    return classify


if __name__ == "__main__":
    # A late cue must raise the level even if the opening is public.
    p = np.array([[.97, .01, .01, .01], [.1, .1, .4, .4]])
    assert window_level(p[:1], .7, .35, True) == 0
    assert window_level(p, .7, .35, True) == 3
    assert window_level(p[::-1], .7, .35, True) == 3
    assert window_level(p, .7, .35, False) == 1
