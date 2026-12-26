"""Pre-commit guardrail for the bench: spent test data unchanged, data schema valid, rules/person self-checks green.

Usage: bench/.venv/bin/python bench/check.py   (run by .githooks/pre-commit)
       python3 bench/check.py --light         (standard library only: hashes, schema, rules/ids/mapping/harness; run by CI)
"""
import glob, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Every held-out block in these files has been scored. A changed file invalidates published numbers:
# if the change is intended, update the hash here AND say why in docs/spec.md.
SPENT = {
    "data.jsonl": "63d2b8f0763e9868b6d751c1b8a3e625a1f5b91169d5074732a5202ed2673cf5",
    "data2.jsonl": "7650c13440106254728fae940cccdd645c73c132fb1142457c66f2017d9fa353",
    "data3.jsonl": "71d945fbf8f22ea6dec8f764cb7a7555fb05aeee382c1762302b8b3c4b78fdee",
}

# Conversation sets scored once (eval_determinism.py); conv_dev.json was tuned on. Hash only, no row schema.
SPENT_CONV = {
    "conv_dev.json": "b0ace31538eb41962ed14cccae493b9419ab418041aa5edb70d27a5345afdb0b",
    "conv_blind.json": "bd02006dc41176900c542f551718f64c4624dc5e70f2e10b5e6fd8b8f622f9f1",
    "conv_blind2.json": "b49cfe50da5c1a87cb4c73800641807740c973e2414a0f54d5e66f9d7dbe94ff",
    "conv_blind3.json": "c87965540b5a1af5749316bc9651b2418f44bb689a556632e5a098d166ab4dcb",
    "conv_blind4.json": "f6d9e0cbf1bfe51a387febba5b1fb980ff3608c83300eaa89dc74f44aaf9c1be",
}

# Published result files (results/eval_*, not results/diagnostic/ or results/latency/): one digest over their names and
# contents. A changed, added or removed file fails; after a new scored set, update the digest in the same commit.
RESULTS = "bdf428cbe48e20902e8c80a9de18f76985678c6521b991e5ff911b7f392b1103"


def results_digest():
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(HERE, "results", "eval_*"))):
        h.update(os.path.basename(f).encode() + b"\0" + hashlib.sha256(open(f, "rb").read()).digest())
    return h.hexdigest()


def main():
    errors, groups = [], {}
    if results_digest() != RESULTS:
        errors.append("results/eval_*: published results changed (see RESULTS in bench/check.py)")
    errors += [f"{f}: spent conversation set changed (see SPENT_CONV in bench/check.py)" for f, want in SPENT_CONV.items()
               if hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest() != want]
    for f, want in SPENT.items():
        path = os.path.join(HERE, f)
        if hashlib.sha256(open(path, "rb").read()).hexdigest() != want:
            errors.append(f"{f}: spent test data changed (see SPENT in bench/check.py)")
        for n, line in enumerate(open(path, encoding="utf-8"), 1):
            try:
                r = json.loads(line)
            except ValueError:
                errors.append(f"{f}:{n}: not JSON"); continue
            if not (isinstance(r.get("text"), str) and r["text"].strip() and type(r.get("label")) is int and r["label"] in range(5)
                    and isinstance(r.get("group"), int) and r.get("lang") in ("fr", "nl", "en")):
                errors.append(f"{f}:{n}: bad row {r}")
            groups.setdefault(r.get("group"), set()).add(f)
    errors += [f"group {g} appears in {sorted(fs)}" for g, fs in groups.items() if len(fs) > 1]

    LIGHT = ("rules.py", "ids.py", "mapping.py", "harness.py")  # no spaCy, Presidio or ONNX needed
    for script in LIGHT if "--light" in sys.argv else ("rules.py", "ids.py", "person.py", "mapping.py", "presidio_setup.py", "harness.py", "eval_leak.py selfcheck"):
        p = subprocess.run([sys.executable, *script.split()], cwd=HERE, capture_output=True, text=True)
        if p.returncode:
            errors.append(f"{script} self-check failed:\n{p.stderr.strip()[-800:]}")

    print("\n".join(errors) or "bench check ok")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
