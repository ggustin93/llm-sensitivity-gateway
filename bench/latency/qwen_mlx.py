import os, time
t0 = time.perf_counter()
import mlx.core as mx
from mlx_lm import load as mlx_load
t_imp = time.perf_counter() - t0
from common import bench, snap
p = snap("Qwen/Qwen3-0.6B")
PROMPT = ("Classe le niveau de sensibilité du message (0 public, 1 interne, 2 personnel, 3 santé/financier).\n"
          "Message : {t}\nNiveau :")

def load():
    m, tok = mlx_load(p)
    labels = mx.array([tok.encode(" " + c)[0] for c in "0123"])
    return tok, m, labels

def call(st, text):
    tok, m, labels = st
    ids = mx.array([tok.encode(PROMPT.format(t=text))])
    h = m.model(ids)[:, -1:]  # last position only, like logits_to_keep=1 on the torch side
    logits = (m.lm_head(h) if hasattr(m, "lm_head") else m.model.embed_tokens.as_linear(h))[0, -1]
    probs = mx.softmax(logits[labels].astype(mx.float32))
    mx.eval(probs)
    return probs

sz = sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p) if f.endswith(".safetensors"))
import json
r = bench("4_qwen3_0.6b_mlx_gpu_bf16", t_imp, load, call, sz)
print(json.dumps({"mlx_peak_mem_mb": round(mx.get_peak_memory() / 1e6)}))
