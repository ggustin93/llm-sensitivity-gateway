"""Where does the ONNX int8 RSS go? Plus int8-vs-fp32 embedding agreement."""
import os, numpy as np, psutil
r = lambda: round(psutil.Process().memory_info().rss / 1e6)
print("python+imports", end=" "); import onnxruntime as ort; from tokenizers import Tokenizer; print(r())
from common import snap, MODELS, texts
p = snap("intfloat/multilingual-e5-small")
tok = Tokenizer.from_file(os.path.join(p, "tokenizer.json")); print("after tokenizer", r())
o = ort.SessionOptions(); o.enable_cpu_mem_arena = False
q = ort.InferenceSession(os.path.join(MODELS, "e5-small-int8.onnx"), o, providers=["CPUExecutionProvider"]); print("after int8 session (arena off)", r())
def emb(s, t):
    e = tok.encode("query: " + t); ids = np.array([e.ids]); am = np.array([e.attention_mask])
    h = s.run(None, {"input_ids": ids, "attention_mask": am})[0].mean(1)[0]; return h / np.linalg.norm(h)
qs = [emb(q, t) for t in texts()]; print("after 20 int8 calls (arena off)", r())
f = ort.InferenceSession(os.path.join(MODELS, "e5-small.onnx"), providers=["CPUExecutionProvider"])
cos = [float(a @ emb(f, t)) for a, t in zip(qs, texts())]
print("int8 vs fp32 cosine min/mean", round(min(cos), 4), round(sum(cos) / len(cos), 4))
