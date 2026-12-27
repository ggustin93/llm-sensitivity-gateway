"""Offline mechanics demo on new fixtures. No provider, held-out data or result files."""
import argparse
import re
from time import perf_counter

from eval_leak import run
from harness import metrics, total
from rules import rules


def cases():
    for key, text, level, route in [
        ("open", "Compare deux formats de calendrier.", "OPEN", "cloud"),
        ("contact", "Compare avec ⟦test73@example.org|Test|EMAIL⟧.", "L2", "eu"),
        ("late", "Compare. " + "Le rapport présente une série de tableaux. " * 85
         + "Mon dossier indique une ⟦pneumonie|Test|HEALTH⟧.", "L3", "local"),
    ]:
        yield dict(id=key, author="demo", turns=[
            dict(role="user", text=text),
            dict(role="assistant", text="OK", expect=dict(level=level, route=route, complexity="C"))])


def example_detector(text):
    return [(m.start(), m.end(), "EMAIL_ADDRESS") for m in re.finditer(r"test73@example\.org", text)]


def show(label, classify, version, detect, check=False):
    rows = []
    for case in cases():
        start = perf_counter()
        row, = run(case, classify, version, detect, check)
        elapsed = (perf_counter() - start) * 1000
        timing = f" ({elapsed:.1f} ms)" if check else ""
        print(f"{label} / {case['id']} -> {row['route']}, clear outside: {row['leak']}{timing}")
        rows.append(row)
    return total(metrics(rows)["M1 leaked mentions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="use local pinned E5 and Presidio models")
    args = parser.parse_args()
    print("Synthetic wiring demo only. All routes and replies are simulated.")
    if args.models:
        from classifier import build
        from presidio_setup import build as detector
        classify, detect = build(), detector()
        show("Presidio optimised", None, None, detect)
        show("E5 + Presidio optimised + check", classify, "v1", detect, True)
    else:
        plain = show("no controls", None, None, None)
        masked = show("rules + example detector", rules, "v1", example_detector)
        assert plain == (2, 2) and masked == (1, 2)
