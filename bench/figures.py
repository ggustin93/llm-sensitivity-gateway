"""Figures of the README, written to docs/assets/. Standard library only, except `verify`.

  python3 figures.py                    writes examples.svg and results.svg
  .venv/bin/python figures.py verify    runs the prototype on the example requests and checks what the figure shows (local models)
results.svg reads the published recount of blind set 4. The example requests were written for the figure: they are not an evaluation.
"""
import json, os, sys
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "docs", "assets")
INK, SOFT, LINE = "#0f172a", "#5b6472", "#e5e7eb"
LOCAL, OUT, REFUSED = "#1f8034", "#2f6fae", "#8a3f55"  # one colour for what leaves: brown for the EU is too close to green for colour-blind readers
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# Five of the nine requests tried on 28/12/2026. The other four: the solar and epilepsy requests in French, and a comparison of flu and cold symptoms
# in both languages. They were rated as expected (OPEN to the cloud model, L3 to the local one).
# request, level given by the prototype, reason (written by hand), route, what leaves (None: nothing), remark
EXAMPLES = [
    ("Compare three ways to store solar energy at home.", "OPEN", "no personal data found", "cloud",
     "Compare three ways to store solar energy at home.", None),
    ("Draft a reply to Claire Dumont (claire.dumont@example.org) and analyse why her order is late.", "L2", "a name and an e-mail address", "eu",
     "Draft a reply to [PERSON_1_…] ([EMAIL_1_…]) and analyse why her order is late.", None),
    ("My son has epilepsy. Analyse what his school should know.", "L3", "health of a relative", "local", None, None),
    ("Why does this login fail? user: admin, password: Tulip-4821!x", "Blocked", "a password", "refused", None, None),
    ("Rédige une réponse à Claire Dumont (claire.dumont@example.org) et analyse le retard de sa commande.", "L3", "rated too high: L2 expected", "local", None,
     "The second request again, in French. The prototype rates it too high."),
]
ROUTES = {"cloud": ("Cloud model", OUT), "eu": ("EU-hosted model", OUT), "local": ("Local model", LOCAL), "refused": ("Refused", REFUSED)}


def text(x, y, s, size=13.5, fill=INK, weight=400, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>'


def swatch(x, y, colour):
    return f'<rect x="{x}" y="{y}" width="12" height="12" rx="3" fill="{colour}"/>'


def wrap(s, width):
    lines = [""]
    for word in s.split():
        if lines[-1] and len(lines[-1]) + 1 + len(word) > width:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    return lines


def svg(name, height, title, desc, body):
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {height}" width="900" height="{height}" role="img" aria-labelledby="t d" font-family="{FONT}">\n'
            f'  <title id="t">{escape(title)}</title>\n  <desc id="d">{escape(desc)}</desc>\n'
            f'  <rect x="0.5" y="0.5" width="899" height="{height - 1}" rx="12" fill="#ffffff" stroke="{LINE}"/>\n')
    with open(os.path.join(ASSETS, name), "w", encoding="utf-8") as f:
        f.write(head + "\n".join("  " + b for b in body) + "\n</svg>\n")


def examples():
    out = [text(x, 34, s, 13, SOFT, 700) for x, s in ((24, "Request"), (300, "Level and reason"), (500, "Simulated outbound text"), (740, "Destination"))]
    y = 50
    for request, level, reason, route, sent, remark in EXAMPLES:
        left, middle = wrap(request, 38), wrap(sent, 32) if sent else ["Nothing"]
        height = max(len(left), len(middle), 2) * 19 + 26 + (22 if remark else 0)
        out.append(f'<path d="M24,{y} H876" stroke="{LINE}"/>')
        top = y + 27
        out += [text(24, top + 19 * i, line) for i, line in enumerate(left)]
        out += [text(300, top, level, 15, INK, 700)] + [text(300, top + 20 + 17 * i, line, 13, SOFT) for i, line in enumerate(wrap(reason, 30))]
        out += [text(500, top + 19 * i, line, 13.5, INK if sent else SOFT) for i, line in enumerate(middle)]
        label, colour = ROUTES[route]
        out += [swatch(740, top - 12, colour), text(760, top - 1, label, 14, INK, 700)]
        if remark:
            out.append(text(24, y + height - 8, remark, 12.5, SOFT))
        y += height
    out += [f'<path d="M24,{y + 6} H876" stroke="{LINE}"/>',
            text(24, y + 30, "Levels, masked text and destinations are those of the prototype, on five requests chosen from nine. Reasons added by hand. Destinations simulated.", 12.5, SOFT)]
    desc = " ".join(f"{r} Level {l}, {why}, destination: {ROUTES[d][0]}." for r, l, why, d, *_ in EXAMPLES)
    svg("examples.svg", y + 48, "Five example requests: level, text sent and destination", desc, out)


def results():
    data = json.load(open(os.path.join(HERE, "results", "eval_leak_blind4_recount.json"), encoding="utf-8"))
    rows = [(label, *read(data, key)) for label, key in (
        ("Presidio alone, optimised", "Presidio optimised alone (per-language models + NISS)"),
        ("Classifier + Presidio + final check", "Classifier + Presidio optimised + rules check (fail closed)"))]
    out, x0, w = [], 300, 500
    at = lambda share: x0 + share / .6 * w
    out += [text(24, 36, "Sensitive mentions sent out in clear", 16, INK, 700), text(24, 56, "Share of eligible mentions, with 95 % interval. Presidio alone has no routing: every request is sent out.", 13, SOFT)]
    for tick in (0, .2, .4, .6):
        out += [f'<path d="M{at(tick):.1f},72 V160" stroke="{LINE}"/>', text(f"{at(tick):.1f}", 178, f"{tick * 100:.0f} %", 12.5, SOFT, anchor="middle")]
    for i, (label, k, n, lo, hi, _) in enumerate(rows):
        y = 96 + 40 * i
        out += [text(24, y + 5, label, 14), f'<path d="M{at(lo):.1f},{y} H{at(hi):.1f}" stroke="{INK}" stroke-width="2" stroke-linecap="round"/>',
                f'<circle cx="{at(k / n):.1f}" cy="{y}" r="6" fill="{INK}" stroke="#ffffff" stroke-width="2"/>', text(f"{at(hi) + 12:.1f}", y + 5, f"{k / n * 100:.1f} %", 14, INK, 700)]
    out += [text(24, 226, "Where the 219 requests went (simulated)", 16, INK, 700)]
    for i, (name, colour) in enumerate((("Kept local", LOCAL), ("Sent out", OUT), ("Refused", REFUSED))):
        out += [swatch(x0 + 110 * i + 200, 215, colour), text(x0 + 110 * i + 218, 226, name, 13, SOFT)]
    for i, (label, *_, routes) in enumerate(rows):
        y, x, total = 246 + 42 * i, x0, sum(routes)
        out.append(text(24, y + 19, label, 14))
        for count, colour in zip(routes, (LOCAL, OUT, REFUSED)):
            if count:
                width = count / total * 576
                out += [f'<rect x="{x:.1f}" y="{y}" width="{width - 2:.1f}" height="28" rx="4" fill="{colour}"/>', text(f"{x + 10:.1f}", y + 19, str(count), 14, "#ffffff", 700)]
                x += width
    out += [text(24, 352, "Routing and refusals both affect these rates: 61 of the 80 requests that could have been sent out stayed local because they were rated too high.", 12.5, SOFT),
            text(24, 371, "Blind set 4, 70 synthetic conversations, scored on 3 November 2026, recounted on 26 December. The code has changed since.", 12.5, SOFT)]
    desc = " ".join(f"{label}: {k} of {n} mentions exposed ({k / n:.1%}, interval {lo:.1%} to {hi:.1%}), "
                    f"{local} requests kept local, {sent} sent out, {refused} refused." for label, k, n, lo, hi, (local, sent, refused) in rows)
    svg("results.svg", 390, "Results on blind set 4: exposure and destinations", desc, out)


def read(data, config):
    """(exposed, eligible, interval low, interval high, (local, sent out, refused)) of one configuration."""
    m, r = data[config]["M1 leaked mentions"], data[config]["routes"]
    return m["k"], m["n"], *m["ci"], (r.get("local", 0), r.get("eu", 0) + r.get("cloud", 0), r.get("refused", 0))


def verify():
    """The prototype still gives the level, the destination and the masked text that examples.svg shows."""
    import re
    from classifier import build
    from harness import EXTERNAL, complexity, request_level, route_for
    from mapping import mask_history
    from presidio_setup import build as detector, leftover
    classify, detect = build(), detector(multilang=True, niss=True)  # C+Popt+R of eval_leak, the configuration of v0.1
    for request, level, _, route, sent, _ in EXAMPLES:
        tier = request_level([request], ["user"], classify)
        masked = mask_history([request], detect)[0][0]
        dest = route_for(tier, complexity(request))
        if dest in EXTERNAL and leftover(masked):
            dest = "refused"
        shown = re.sub(r"_[0-9a-f]{16}\]", "_…]", masked) if dest in EXTERNAL else None
        assert (tier, dest, shown) == (level, route, sent), (request, tier, dest, shown)
    print("figures: the prototype gives what examples.svg shows")


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        verify()
    else:
        examples()
        results()
