"""Can the 5 MB sentencepiece model replace tokenizer.json (~400 MB RSS)? Checks ids match."""
import os, psutil, time
r = lambda: round(psutil.Process().memory_info().rss / 1e6)
import sentencepiece as spm
from common import snap, texts
p = snap("intfloat/multilingual-e5-small"); b = r()
sp = spm.SentencePieceProcessor(model_file=os.path.join(p, "sentencepiece.bpe.model"))
print("spm RSS delta MB", r() - b)
def ids(t):  # XLM-R/fairseq mapping: spm id + 1, spm unk(0) -> 3, wrap with <s>=0 ... </s>=2
    return [0] + [i + 1 if i else 3 for i in sp.encode(t)] + [2]
from tokenizers import Tokenizer
tk = Tokenizer.from_file(os.path.join(p, "tokenizer.json"))
ok = all(ids("query: " + t) == tk.encode("query: " + t).ids for t in texts())
t0 = time.perf_counter(); [ids(t) for t in texts() * 10]; print("ids identical:", ok, "| spm ms/text", round((time.perf_counter() - t0) * 1e3 / 200, 3))
