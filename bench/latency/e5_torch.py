import os, time, sys
t0 = time.perf_counter()
import torch
from transformers import AutoModel, AutoTokenizer
t_imp = time.perf_counter() - t0
from common import bench, snap
p = snap("intfloat/multilingual-e5-small")

def load():
    tok = AutoTokenizer.from_pretrained(p)
    m = AutoModel.from_pretrained(p).eval()
    return tok, m

@torch.inference_mode()
def call(st, text):
    tok, m = st
    x = tok("query: " + text, return_tensors="pt", truncation=True, max_length=512)
    h = m(**x).last_hidden_state
    mask = x["attention_mask"].unsqueeze(-1).float()
    e = (h * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(e, dim=-1)

bench("1_e5_torch_cpu_fp32", t_imp, load, call, os.path.getsize(os.path.join(p, "model.safetensors")),
      {"torch_threads": torch.get_num_threads()})
