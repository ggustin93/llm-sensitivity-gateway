"""Presidio as a second layer: what does masking catch if it runs on EVERY tier, including OPEN?

Usage: nice -n 10 env OMP_NUM_THREADS=2 .venv/bin/python eval_presidio.py
Config = spec v0.1: one French pipeline (fr_core_news_lg) for all text, default recognizers, phone regions BE/FR/NL.
Masked entities: PERSON, LOCATION, EMAIL_ADDRESS, PHONE_NUMBER, IBAN_CODE. No span ground truth exists, so
"covered" means at least one entity was masked (an upper bound on protection); read the samples.
Writes runs/eval_presidio-*/eval_presidio.{json,md}.
"""
from latency.common import new_run
import json, os, resource, sys, time
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import PhoneRecognizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lvl import rate, fmt  # noqa: E402

ENTITIES = ["PERSON", "LOCATION", "EMAIL_ADDRESS", "PHONE_NUMBER", "IBAN_CODE"]
rows = [json.loads(l) for f in ("data.jsonl", "data2.jsonl", "data3.jsonl") for l in open(os.path.join(HERE, f))]
rows = [r for r in rows if r["label"] < 4]  # secrets are not Presidio's job

t0 = time.perf_counter()
nlp = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy",
                                           "models": [{"lang_code": "fr", "model_name": "fr_core_news_lg"}]}).create_engine()
an = AnalyzerEngine(nlp_engine=nlp, supported_languages=["fr"])
an.registry.add_recognizer(PhoneRecognizer(supported_language="fr", supported_regions=("BE", "FR", "NL")))
load_s = time.perf_counter() - t0
an.analyze(text="Bonjour Marie", language="fr", entities=ENTITIES)  # warm-up

found, ms = [], []
for r in rows:
    t = time.perf_counter()
    res = an.analyze(text=r["text"], language="fr", entities=ENTITIES)
    ms.append((time.perf_counter() - t) * 1e3)
    found.append(sorted({x.entity_type for x in res}))
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # macOS: bytes
pct = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(len(xs) * p / 100))]


def cov(mask):
    idx = [i for i, r in enumerate(rows) if mask(r)]
    return rate(sum(bool(found[i]) for i in idx), len(idx))


# texts the classifier missed (gate xx): dev/held-out (eval_person.json) and the fresh blind test (eval_fresh.json)
missed = [m.split(": ", 1)[1] for m in json.load(open(os.path.join(HERE, "results", "eval_person.json")))["misses"]]
missed += [m.split(": ", 1)[1] for m in json.load(open(os.path.join(HERE, "results", "eval_fresh.json")))["misses"]["gate xx_ent_wiki_sm"]]
by_text = {r["text"]: f for r, f in zip(rows, found)}
out = {"rows": len(rows), "load_s": round(load_s, 1), "p50_ms": round(pct(ms, 50), 1), "p95_ms": round(pct(ms, 95), 1),
       "peak_rss_mb": round(peak), "torch_installed": "torch" in sys.modules,
       "coverage": {f"L{l}": cov(lambda r, l=l: r["label"] == l) for l in range(4)}
                   | {f"L2/L3 {g}": cov(lambda r, g=g: r["label"] >= 2 and r["lang"] == g) for g in ("fr", "nl", "en")},
       "classifier_misses": [{"text": t, "masked": by_text.get(t)} for t in dict.fromkeys(missed)],
       "uncovered_L2L3": [r["text"] for r, f in zip(rows, found) if r["label"] >= 2 and not f][:25],
       "masked_L0L1": [f"{r['text']} {f}" for r, f in zip(rows, found) if r["label"] < 2 and f][:25]}
output = new_run("eval_presidio")
json.dump(out, open(os.path.join(output, "eval_presidio.json"), "x"), ensure_ascii=False, indent=1)

md = ["# Presidio on every tier (fr_core_news_lg, spec v0.1 config)\n",
      f"{len(rows)} synthetic non-Blocked rows (data + data2 + data3). \"Covered\" = at least one of {', '.join(ENTITIES)} masked; "
      f"an upper bound, not a guarantee that every identifier is masked. Latency p50 {out['p50_ms']} ms, p95 {out['p95_ms']} ms; "
      f"load {out['load_s']} s; peak RSS {out['peak_rss_mb']} MB (torch imported: {out['torch_installed']}).\n",
      "| Rows | Covered |", "|---|---|", *[f"| {k} | {fmt(v)} |" for k, v in out["coverage"].items()],
      "\n## Requests the classifier missed (gate xx)\n", *[f"- {m['text']} → {m['masked'] or 'nothing masked'}" for m in out["classifier_misses"]],
      "\n## L2/L3 with nothing masked (first 25)\n", *[f"- {t}" for t in out["uncovered_L2L3"]],
      "\n## L0/L1 with something masked (first 25)\n", *[f"- {t}" for t in out["masked_L0L1"]]]
open(os.path.join(output, "eval_presidio.md"), "x").write("\n".join(md) + "\n")
print("\n".join(md))
