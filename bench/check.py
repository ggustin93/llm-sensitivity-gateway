"""Pre-commit guardrail for the bench: spent test data unchanged, data schema valid, rules/person self-checks green.

Usage: bench/.venv/bin/python bench/check.py   (run by .githooks/pre-commit and CI; packages: requirements-check.txt)
       python3 bench/check.py --light         (standard library only: hashes, schema, rules/ids/mapping/harness; run by CI)
       ... --since <tag>                      (CI: spent data, results and hash lines unchanged since that tag)
"""
import ast, glob, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Every held-out block in these files has been scored. A changed file invalidates published numbers:
# if the change is intended, update the hash here AND say why in docs/spec.md.
SPENT = {
    "data.jsonl": "63d2b8f0763e9868b6d751c1b8a3e625a1f5b91169d5074732a5202ed2673cf5",
    "data2.jsonl": "7650c13440106254728fae940cccdd645c73c132fb1142457c66f2017d9fa353",
    "data3.jsonl": "71d945fbf8f22ea6dec8f764cb7a7555fb05aeee382c1762302b8b3c4b78fdee",
}

# Conversation sets scored once or used for tuning (conv_dev.json, conv_dev2.json).
SPENT_CONV = {
    "conv_dev.json": "b0ace31538eb41962ed14cccae493b9419ab418041aa5edb70d27a5345afdb0b",
    "conv_dev2.json": "44f3f82c0b4d69680c023d9aead162c3ea38d46a93aba1b3a1a3ea83a23f4aac",
    "conv_blind.json": "bd02006dc41176900c542f551718f64c4624dc5e70f2e10b5e6fd8b8f622f9f1",
    "conv_blind2.json": "b49cfe50da5c1a87cb4c73800641807740c973e2414a0f54d5e66f9d7dbe94ff",
    "conv_blind3.json": "c87965540b5a1af5749316bc9651b2418f44bb689a556632e5a098d166ab4dcb",
    "conv_blind4.json": "f6d9e0cbf1bfe51a387febba5b1fb980ff3608c83300eaa89dc74f44aaf9c1be",
}

# Published result files (results/eval_*, not results/diagnostic/ or results/latency/): one digest over their names and
# contents. A changed, added or removed file fails; after a new scored set, update the digest in the same commit.
RESULTS = "98c590942072b07790153268e97ce1bf7e557fd34ea52d26c5256f120e98b7e3"


def results_digest():
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(HERE, "results", "eval_*"))):
        h.update(os.path.basename(f).encode() + b"\0" + hashlib.sha256(open(f, "rb").read()).digest())
    return h.hexdigest()


def conv_errors(name, convs):
    """Structure of a conversation set, in both formats read by harness.parse."""
    if not isinstance(convs, list) or not convs:
        return [f"{name}: expected a non-empty list of conversations"]
    errors, ids = [], set()
    for i, conv in enumerate(convs):
        new = isinstance(conv, dict)  # new format: {id, author, turns: [{role, text, expect}]}; old: [[role, text]]
        cid = conv.get("id") if new else f"c{i}"
        if not isinstance(cid, str) or not cid.strip() or cid in ids:
            errors.append(f"{name}[{i}]: missing or duplicate id")
        else:
            ids.add(cid)
        if new and not (isinstance(conv.get("author"), str) and conv["author"].strip()):
            errors.append(f"{name}[{i}]: bad author")
        turns = conv.get("turns") if new else conv
        if not isinstance(turns, list) or not turns:
            errors.append(f"{name}[{i}]: no turns")
            continue
        has_request = False
        for j, turn in enumerate(turns):
            if not new:
                turn = {"role": turn[0], "text": turn[1]} if isinstance(turn, list) and len(turn) == 2 else {}
            ok = isinstance(turn, dict) and turn.get("role") in ("system", "user", "assistant", "tool") and isinstance(turn.get("text"), str)
            has_request |= ok and turn["role"] == "assistant"
            if ok and new and turn["role"] == "assistant":  # every request of a new-format set has an expected outcome
                e = turn.get("expect")
                ok = (isinstance(e, dict) and e.get("level") in ("OPEN", "L2", "L3", "Blocked") and e.get("complexity") in ("S", "M", "C")
                      and e.get("route") in ("local", "eu", "cloud", "refused"))
            if not ok:
                errors.append(f"{name}[{i}] turn {j}: bad turn")
        if not has_request:
            errors.append(f"{name}[{i}]: no request")
    return errors


def since_errors(ref):
    """Against a tag: spent data and published results byte-identical (new files allowed), hash lines still present.
    The hashes sit next to the data, so a set and its hash can change together; a tag is the fixed point."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True)
    diff, old = git("diff", "--name-status", ref, "--", "data*.jsonl", "conv_*.json", "results/eval_*"), git("show", f"{ref}:./check.py")
    if diff.returncode or old.returncode:
        return [f"--since {ref}: {(diff.stderr or old.stderr).strip()}"]
    errors = [f"{line.split(chr(9))[-1]}: changed or removed since {ref}" for line in diff.stdout.splitlines() if not line.startswith("A")]
    # Read the tagged literals without executing historical code. Comments and quoting have no effect.
    tagged = {node.targets[0].id: node.value for node in ast.parse(old.stdout).body
              if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    for key, live in (("SPENT", SPENT), ("SPENT_CONV", SPENT_CONV)):
        for name, digest in ast.literal_eval(tagged[key]).items():
            if live.get(name) != digest:
                errors.append(f"{name}: hash changed or removed from {key} since {ref}")
    return errors


def valid_row(r):
    return (isinstance(r, dict) and isinstance(r.get("text"), str) and r["text"].strip()
            and type(r.get("label")) is int and r["label"] in range(5)
            and type(r.get("group")) is int and r.get("lang") in ("fr", "nl", "en"))


def main():
    errors, groups = [], {}
    if "--since" in sys.argv:
        errors += since_errors(sys.argv[sys.argv.index("--since") + 1])
    for path in sorted(glob.glob(os.path.join(HERE, "conv_*.json"))):
        with open(path, encoding="utf-8") as f:
            errors += conv_errors(os.path.basename(path), json.load(f))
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
            if not valid_row(r):
                errors.append(f"{f}:{n}: bad row {r}"); continue
            groups.setdefault(r.get("group"), set()).add(f)
    errors += [f"group {g} appears in {sorted(fs)}" for g, fs in groups.items() if len(fs) > 1]

    LIGHT = ("rules.py", "ids.py", "mapping.py", "harness.py", "demo.py")  # no spaCy, Presidio or ONNX needed
    FULL = ("rules.py", "ids.py", "person.py", "lvl.py", "classifier.py", "mapping.py", "check_render.py", "presidio_setup.py", "harness.py", "eval_leak.py selfcheck", "eval_dev2.py selfcheck")
    scripts = LIGHT if "--light" in sys.argv else FULL
    for script in (*scripts, "review_labels.py selfcheck", "plan_power.py selfcheck", "make_dev2.py selfcheck"):
        p = subprocess.run([sys.executable, *script.split()], cwd=HERE, capture_output=True, text=True)
        if p.returncode:
            errors.append(f"{script} self-check failed:\n{p.stderr.strip()[-800:]}")

    print("\n".join(errors) or "bench check ok")
    return 1 if errors else 0


if __name__ == "__main__":
    from unittest.mock import patch

    row = dict(text="Vert", label=0, group=8, lang="fr")
    assert valid_row(row) and not any(map(valid_row, [None, dict(row, group=True), dict(row, label=False)]))
    sample = dict(id="c9", author="Z", turns=[dict(role="user", text="Bleu"),
                  dict(role="assistant", text="Oui", expect=dict(level="OPEN", complexity="S", route="local"))])
    assert not conv_errors("demo", [sample, [["user", "Red"], ["assistant", "Yes"]]])
    assert not conv_errors("demo", [dict(sample, turns=[dict(role="system", text="Rouge"), *sample["turns"]])])
    for bad in ([], {}, [sample, sample], [dict(sample, author=[])], [dict(sample, id="")],
                [dict(sample, turns=sample["turns"][:1])], [dict(sample, turns=[dict(sample["turns"][1], expect={})])],
                [[["assistant", 7]]]):
        assert conv_errors("demo", bad)
    # Simulate git diff/show at a tag without a checkout. A commented entry is missing from the live registry.
    digest = "a" * 64
    old = f"SPENT = {{'data-x.jsonl': '{digest}'}}\nSPENT_CONV = {{'conv_x.json': '{digest}'}}"
    def result(stdout):
        return subprocess.CompletedProcess([], 0, stdout, "")
    with patch.dict(SPENT, {"data-x.jsonl": digest}), patch.dict(SPENT_CONV, {"conv_x.json": digest}):
        with patch("subprocess.run", side_effect=[result("A\tbench/conv_y.json"), result(old)]):
            assert not since_errors("test")
        del SPENT_CONV["conv_x.json"]
        SPENT["data-x.jsonl"] = "b" * 64
        with patch("subprocess.run", side_effect=[result("M\tbench/results/eval_x.md"), result(old)]):
            problems = since_errors("test")
            assert len(problems) == 3 and all(any(f in e for e in problems) for f in ("eval_x.md", "data-x.jsonl", "conv_x.json"))
    # Feed the hook a fake ref locally. A mixed-case URL must still reject unknown history.
    hook = os.path.join(HERE, "..", ".githooks", "pre-push")
    if "--since" in sys.argv and os.name == "posix" and os.path.isfile(hook):
        def hook_status(sha):
            return subprocess.run(["sh", hook, "demo", "https://example.invalid/LLM-Sensitivity-Gateway.git"],
                                  input=f"refs/heads/demo {sha} refs/heads/demo {'0' * 40}\n",
                                  text=True, capture_output=True).returncode
        assert hook_status("f" * 40) == 1 and hook_status("0" * 40) == 0
    sys.exit(main())
