"""Latency/RSS of the person gate (bench/person.py), alone or with e5-small int8 + sentencepiece.

Usage: ../.venv/bin/python person_gate.py <PERSON_NER models, comma-separated> [e5]
"""
import os, sys, time
os.environ["PERSON_NER"] = sys.argv[1]
WITH_E5 = len(sys.argv) > 2 and sys.argv[2] == "e5"
t0 = time.perf_counter()
import numpy as np, onnxruntime as ort, sentencepiece as spm, spacy
from common import bench, snap, MODELS, ROOT
sys.path.insert(0, ROOT)
import person
t_imp = time.perf_counter() - t0


def load():
    person._nlps()
    if not WITH_E5:
        return None
    p = snap("intfloat/multilingual-e5-small")
    return (spm.SentencePieceProcessor(model_file=os.path.join(p, "sentencepiece.bpe.model")),
            ort.InferenceSession(os.path.join(MODELS, "e5-small-int8.onnx"), providers=["CPUExecutionProvider"]))


def call(st, text):
    if st:
        sp, s = st
        x = np.array([[0] + [i + 1 if i else 3 for i in sp.encode("query: " + text.strip())][:510] + [2]])
        s.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})
    return person.cues(text)


disk = sum(os.path.getsize(os.path.join(dp, f)) for m in person.NER
           for dp, _, fs in os.walk(os.path.dirname(spacy.util.get_package_path(m))) if m in dp for f in fs)
if WITH_E5:
    disk += os.path.getsize(os.path.join(MODELS, "e5-small-int8.onnx"))
bench(f"5_person_gate_{'+'.join(person.NER)}{'_e5' if WITH_E5 else ''}",
      t_imp, load, call, disk)
