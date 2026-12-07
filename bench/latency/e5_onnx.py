"""Runtime path the spec proposes: onnxruntime + tokenizers, no torch import."""
import os, sys, time
t0 = time.perf_counter()
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
t_imp = time.perf_counter() - t0
from common import bench, snap, MODELS
variant = sys.argv[1] if len(sys.argv) > 1 else "int8"
size = sys.argv[2] if len(sys.argv) > 2 else "small"
model = os.path.join(MODELS, f"e5-{size}-int8.onnx" if variant.startswith("int8") else f"e5-{size}.onnx")
p = snap(f"intfloat/multilingual-e5-{size}")

class Spm:  # 5 MB sentencepiece model instead of tokenizer.json; same ids as HF except a trailing-space token
    def __init__(s, path):
        import sentencepiece as spm; s.sp = spm.SentencePieceProcessor(model_file=path)
    def encode(s, t):
        ids = [0] + [i + 1 if i else 3 for i in s.sp.encode(t)][:510] + [2]
        return type("E", (), {"ids": ids, "attention_mask": [1] * len(ids)})

def load():
    if variant.endswith("spm"):
        return Spm(os.path.join(p, "sentencepiece.bpe.model")), ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(os.path.join(p, "tokenizer.json"))
    tok.enable_truncation(512)
    s = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    return tok, s

def call(st, text):
    tok, s = st
    enc = tok.encode("query: " + text)
    ids = np.array([enc.ids], dtype=np.int64); am = np.array([enc.attention_mask], dtype=np.int64)
    h = s.run(None, {"input_ids": ids, "attention_mask": am})[0]
    m = am[..., None].astype(np.float32)
    e = (h * m).sum(1) / m.sum(1)
    return e / np.linalg.norm(e, axis=-1, keepdims=True)

bench(f"2_e5{'' if size == 'small' else '-' + size}_onnx_{variant}_cpu", t_imp, load, call, os.path.getsize(model))
