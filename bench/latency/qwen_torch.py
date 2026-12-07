"""OpenJev-style scoring: one forward pass, read next-token logits over label tokens."""
import os, sys, time
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
repo = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-0.6B"
t0 = time.perf_counter()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
t_imp = time.perf_counter() - t0
from common import bench, snap
p = snap(repo)
PROMPT = ("Classe le niveau de sensibilité du message (0 public, 1 interne, 2 personnel, 3 santé/financier).\n"
          "Message : {t}\nNiveau :")

def load():
    tok = AutoTokenizer.from_pretrained(p)
    dt = torch.float32 if dev == "cpu" else torch.float16
    m = AutoModelForCausalLM.from_pretrained(p, dtype=dt).to(dev).eval()
    labels = [tok.encode(" " + c)[0] for c in "0123"]
    return tok, m, labels

@torch.inference_mode()
def call(st, text):
    tok, m, labels = st
    x = tok(PROMPT.format(t=text), return_tensors="pt").to(dev)
    logits = m(**x, use_cache=False, logits_to_keep=1).logits[0, -1]
    probs = torch.softmax(logits[labels].float(), -1).cpu()  # .cpu() syncs MPS
    return probs

sz = sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p) if f.endswith(".safetensors"))
bench(f"3_qwen3_0.6b_torch_{dev}", t_imp, load, call, sz, {"torch_threads": torch.get_num_threads()})
