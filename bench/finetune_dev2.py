"""Challenger B of ticket 09: every layer of e5-small trained (word table frozen) on development set 2, against its frozen vectors (plan_dev2.md).

  .venv/bin/python finetune_dev2.py     needs the features cached by eval_dev2.py; report in runs/dev2/finetune.md
Same five folds by conversation as eval_dev2.py, no inner folds: it compares ranking (AUC) and the price of each recall level, it does
not set a threshold. Added after the first comparison was read, so it can only suggest what to measure next. Development figures.
"""
import json, os, random, time

import numpy as np

import eval_dev2 as e
import lvl

EPOCHS, RATE, BATCH, PIECES, SEED = 3, 3e-5, 16, 1024, 0  # PIECES: tokens held at once, padding included
OPEN_WINDOWS = 8  # harmless windows kept per conversation, reweighted: the padding files would take most of the time


def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(((a[:, None] > b).mean() + (a[:, None] >= b).mean()) / 2)


def curve(rs, proba):
    s, y = np.array([e.score_of(r, proba, 2, True) for r in rs]), np.array([r["y"] for r in rs])
    out = [f"{auc(s[y == 2], s[y < 2]):.3f}", f"{auc(s[y == 2], s[y == 1]):.3f}", f"{auc(s[y == 2], s[y == 0]):.3f}"]
    floor = [any(f["rules"] == 3 for f in e.kept(r, True)) for r in rs if r["y"] == 2]
    for recall in (.98, .95, .9):
        out.append(f"{int((s[y < 2] >= e.cut(list(s[y == 2]), floor, recall)).sum())}/{int((y < 2).sum())}")
    return " | ".join(out)


def train(torch, texts, labels, weights, device):
    from transformers import AutoModel
    torch.manual_seed(SEED)
    body = AutoModel.from_pretrained(lvl.snap("intfloat/multilingual-e5-small")).to(device).train()
    body.embeddings.word_embeddings.requires_grad_(False)  # 250,000 words: most of the memory, and few of them are in this set
    head = torch.nn.Linear(body.config.hidden_size, 3).to(device)
    opt = torch.optim.AdamW([*(p for p in body.parameters() if p.requires_grad), *head.parameters()], lr=RATE, weight_decay=.01)
    steps, order, rng = EPOCHS * (len(texts) // BATCH + 1), list(range(len(texts))), random.Random(SEED)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / (steps * .1), max(0., (steps - i) / (steps * .9))))
    for _ in range(EPOCHS):
        rng.shuffle(order)
        blocks = [sorted(order[i:i + BATCH * 20], key=lambda j: len(texts[j])) for i in range(0, len(order), BATCH * 20)]
        batches = [b[i:i + BATCH] for b in blocks for i in range(0, len(b), BATCH)]
        rng.shuffle(batches)
        for i, b in enumerate(batches):
            size = max(1, PIECES // width(max(len(texts[j]) for j in b)))
            for part in (b[k:k + size] for k in range(0, len(b), size)):  # same gradient as the whole batch, in smaller pieces
                loss = torch.nn.functional.cross_entropy(run(torch, body, head, [texts[j] for j in part], device),
                                                         torch.tensor([labels[j] for j in part], device=device), reduction="none")
                ((loss * torch.tensor([weights[j] for j in part], device=device, dtype=torch.float32)).sum() / len(b)).backward()
            torch.nn.utils.clip_grad_norm_(body.parameters(), 1.)
            opt.step(); plan.step(); opt.zero_grad()
            if device == "mps" and i % 5 == 0:
                torch.mps.empty_cache()
    return body.eval(), head.eval()


def width(n):
    """Padded length: few distinct shapes, or the memory cache of the GPU keeps growing."""
    return next(w for w in (32, 64, 128, 256, 384, 512) if n <= w)


def run(torch, body, head, chunks, device):
    n = width(max(map(len, chunks)))
    ids = torch.tensor([c + [1] * (n - len(c)) for c in chunks], device=device)
    mask = torch.tensor([[1] * len(c) + [0] * (n - len(c)) for c in chunks], device=device)
    h = body(input_ids=ids, attention_mask=mask).last_hidden_state
    return head((h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))


def main():
    import sentencepiece as spm
    import torch
    path = os.path.join(e.HERE, "conv_dev2.json"); raw = open(path, "rb").read(); convs = json.loads(raw)
    data = e.features(convs, e.cache_path(raw))
    sp = spm.SentencePieceProcessor(model_file=os.path.join(lvl.snap("intfloat/multilingual-e5-small"), "sentencepiece.bpe.model"))
    rs, device = e.requests(convs, data["turns"]), "mps" if torch.backends.mps.is_available() else "cpu"
    old = [r for r in lvl.load().rows + [json.loads(l) for l in open(os.path.join(e.HERE, "data3.jsonl"))] if r["label"] < 4]
    base = [(lvl.ids(sp, r["text"]), max(r["label"] - 1, 0)) for r in old]
    chunks = [[list(lvl.windows(sp, e.spans(t)[0])) for t in c["turns"]] for c in convs]
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(.35)  # fail rather than push the machine into swap
    frozen, full, start = {}, {}, time.time()
    for k, part in enumerate(e.folds(range(len(convs)), 5, 0)):
        rest = [c for c in range(len(convs)) if c not in part]
        p = e.head(data, set(rest), False)
        X, y, w = [x for x, _ in base], [l for _, l in base], [1.] * len(base)
        for c in rest:
            mine = [(x, l) for xs, f in zip(chunks[c], data["turns"][c]) for x, l in zip(xs, f["y"]) if l is not None]
            share, calm = len(base) / len(rest) / len(mine), [m for m in mine if m[1] == 0]  # weights as in eval_dev2.head
            some = random.Random(c).sample(calm, min(len(calm), OPEN_WINDOWS))
            for (x, l), v in [(m, share) for m in mine if m[1]] + [(m, share * len(calm) / len(some)) for m in some]:
                X.append(x); y.append(l); w.append(v)
        total = np.bincount(y, weights=w)
        w = [a * sum(total) / 3 / total[l] for a, l in zip(w, y)]
        scale = sum(w) / len(w)
        body, head = train(torch, X, y, [a / scale for a in w], device)
        with torch.no_grad():
            for c in part:
                for xs, f in zip(chunks[c], data["turns"][c]):
                    frozen[id(f)] = p(f)
                    full[id(f)] = torch.cat([run(torch, body, head, xs[i:i + 4], device).softmax(1).cpu() for i in range(0, len(xs), 4)]).numpy()
        del body, head
        if device == "mps":
            torch.mps.empty_cache()
        print(f"fold {k + 1}/5, {time.time() - start:.0f} s", flush=True)
    out = ["# Challenger B on development set 2\n", "Development figures, out of fold, answers skipped, person gate as in v1.\n",
           "| Model | AUC L3 against the rest | against L2 | against OPEN | OPEN and L2 requests called L3 at 98 % recall | at 95 % | at 90 % |", "|---|---|---|---|---|---|---|",
           "| v1 | " + curve(rs, e.v1_proba) + " |", "| frozen vectors, head retrained | " + curve(rs, lambda f: frozen[id(f)]) + " |",
           "| e5-small, all layers trained | " + curve(rs, lambda f: full[id(f)]) + " |",
           "| mean of the last two | " + curve(rs, lambda f: (frozen[id(f)] + full[id(f)]) / 2) + " |"]
    open(os.path.join(e.HERE, "runs", "dev2", "finetune.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    assert auc([2, 3], [1, 2]) == .875
    main()
