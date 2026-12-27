"""Prepare independent human review sheets and compare them locally. No model or network."""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from check import conv_errors
from harness import RANK, TYPES, parse

ACTIONS = ("local", "eu", "cloud", "refused")


def packet(convs, count=30, seed=5):
    """Sample across highest expected tier. Remove all annotations, source IDs and author metadata."""
    errors = conv_errors("candidate", convs)
    if errors or not all(isinstance(c, dict) for c in convs):
        raise ValueError("invalid candidate or legacy format")
    rng = random.Random(seed)
    buckets = {level: [] for level in RANK}
    for c in convs:
        highest = max((t["expect"]["level"] for t in c["turns"] if t["role"] == "assistant"), key=RANK.get)
        buckets[highest].append(c)
    if count > len(convs):
        raise ValueError("too few conversations")
    for group in buckets.values():
        rng.shuffle(group)
    chosen = []
    while len(chosen) < count:
        for group in buckets.values():
            if group and len(chosen) < count:
                chosen.append(group.pop())
    rng.shuffle(chosen)
    sheets, key = [], {}
    for i, c in enumerate(chosen, 1):
        code = f"case-{i:03d}"
        key[code] = c["id"]
        turns = []
        for turn in parse(c)["turns"]:
            if "⟦" in turn["text"] or "⟧" in turn["text"]:
                raise ValueError("malformed annotation")
            t = {"role": turn["role"], "text": turn["text"], "mentions": None}
            if turn["role"] == "assistant":
                t.update(level=None, needs_large_model=None, expected_action=None)
            turns.append(t)
        sheets.append({"case": code, "turns": turns})
    return sheets, key


def manifest(sheet):
    """Digest of what the reviewers were given: cases, order, roles and texts, without their answers."""
    given = [[case["case"], [[t["role"], t["text"]] for t in case["turns"]]] for case in sheet]
    return hashlib.sha256(json.dumps(given, ensure_ascii=False).encode()).hexdigest()


def answers(sheet):
    out = {}
    for case in sheet:
        for i, t in enumerate(case["turns"]):
            key = case["case"], i
            if key in out:
                raise ValueError("duplicate turn")
            spans = {}
            if not isinstance(t["mentions"], list):
                raise ValueError("review every turn, using [] for no mentions")
            for m in t["mentions"]:
                start, end = m["start"], m["end"]
                if not (type(start) is type(end) is int and 0 <= start < end <= len(t["text"])
                        and m["type"] in TYPES | {"PUBLIC"} and isinstance(m["identity"], str)
                        and m["identity"].strip() and (start, end) not in spans):
                    raise ValueError("invalid span, type or identity")
                spans[start, end] = m["type"], m["identity"]
            level = large = action = None
            if t["role"] == "assistant":
                level, large = t["level"], t["needs_large_model"]
                action = t["expected_action"]
                if level not in RANK or type(large) is not bool or action not in ACTIONS:
                    raise ValueError("missing request decision")
            out[key] = (t["role"], t["text"], spans, level, large, action)
    return out


def compare(first, second, given):
    """`given` is the manifest frozen by `prepare`: a turn missing from both sheets must not pass unnoticed."""
    if manifest(first) != given or manifest(second) != given:
        raise ValueError("cases, turns, roles or texts differ from the prepared sheets")
    a, b = answers(first), answers(second)
    if not a:
        raise ValueError("empty sheets")
    counts, conflicts = Counter(), []
    links = [{}, {}]
    for key in sorted(a):
        diffs = []
        if a[key][0] == "assistant":
            counts["requests"] += 1
            for i, kind in ((3, "level"), (4, "needs_large_model"), (5, "expected_action")):
                if a[key][i] == b[key][i]:
                    counts[kind + "_agree"] += 1
                else:
                    diffs.append(kind)
        left, right = a[key][2], b[key][2]
        counts["spans_first"] += len(left)
        counts["spans_second"] += len(right)
        if left.keys() != right.keys():
            diffs.append("span")
        for span in sorted(left.keys() & right.keys()):
            if left[span][0] != right[span][0]:
                diffs.append("type")
                continue
            counts["matched_typed_spans"] += 1
            if left[span][0] == "PUBLIC":
                continue
            # Canonicalise local identity labels by first aligned occurrence.
            for link, values in zip(links, (left, right)):
                link.setdefault((key[0], values[span][1]), (key, span))
            if links[0][key[0], left[span][1]] != links[1][key[0], right[span][1]]:
                diffs.append("identity")
        if diffs:
            conflicts.append({"case": key[0], "turn": key[1], "review": sorted(set(diffs))})
    return {"counts": dict(counts), "adjudicate": conflicts}


def selfcheck():
    from copy import deepcopy
    turns = [dict(role="user", text="⟦Una|hidden|PERSON⟧ et ⟦Una|hidden|PERSON⟧"),
             dict(role="assistant", text="Oui", expect=dict(level="L2", complexity="S", route="local"))]
    sheet, key = packet([dict(id="private-id", author="author-X", turns=turns)], count=1)
    assert key["case-001"] == "private-id"
    assert all(x not in json.dumps(sheet) for x in ("author-X", "private-id", "hidden", "L2", "PERSON"))
    given = manifest(sheet)
    first, reply = sheet[0]["turns"]
    first["mentions"] = [dict(start=i, end=i + 3, type="PERSON", identity="x") for i in [0, 7]]
    reply.update(mentions=[], level="L2", needs_large_model=False, expected_action="local")
    other = deepcopy(sheet)
    for m in other[0]["turns"][0]["mentions"]:
        m["identity"] = "y"
    assert not compare(sheet, other, given)["adjudicate"]
    other[0]["turns"][1]["expected_action"] = "cloud"
    assert compare(sheet, other, given)["adjudicate"][0]["review"] == ["expected_action"]
    other[0]["turns"][1]["expected_action"] = "local"
    other[0]["turns"][0]["mentions"][1]["identity"] = "z"
    other[0]["turns"][1]["level"] = "L3"
    assert [c["review"] for c in compare(sheet, other, given)["adjudicate"]] == [["identity"], ["level"]]
    short = [dict(case, turns=case["turns"][:1]) for case in sheet]
    other[0]["turns"][0]["text"] += "x"
    for pair in ((sheet, other), (short, short)):
        try:
            compare(*pair, given)
            raise AssertionError("altered sheet accepted")
        except ValueError:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("selfcheck")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("candidate", type=Path)
    prepare.add_argument("folder", type=Path)
    check = commands.add_parser("compare")
    check.add_argument("first", type=Path)
    check.add_argument("second", type=Path)
    check.add_argument("coordinator", type=Path)
    args = parser.parse_args()
    if args.action == "selfcheck":
        selfcheck()
    elif args.action == "prepare":
        from check import SPENT_CONV
        raw = args.candidate.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if args.candidate.name in SPENT_CONV or digest in SPENT_CONV.values():
            parser.error("use an unpublished candidate")
        sheet, key = packet(json.loads(raw))
        args.folder.mkdir(parents=True, exist_ok=False)
        for name, data in [("A", sheet), ("B", sheet), ("coordinator", dict(sha256=digest, manifest=manifest(sheet), key=key))]:
            with (args.folder / (name + ".json")).open("x", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
    else:
        first, second, frozen = (json.loads(p.read_bytes()) for p in (args.first, args.second, args.coordinator))
        print(json.dumps(compare(first, second, frozen["manifest"]), indent=2))
