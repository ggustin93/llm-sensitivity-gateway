"""Shared test strings, timing loop and RSS reporting. One setup per process."""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # bench/

MODELS = os.path.join(ROOT, ".cache", "models")
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".cache", "hf"))
HUB = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ["HF_HOME"], "hub")
REVISIONS = {  # Hugging Face commits read on 26/12/2026; runs before that date did not record theirs
    "intfloat/multilingual-e5-small": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    "intfloat/multilingual-e5-base": "d128750597153bb5987e10b1c3493a34e5a4502a",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
}

_BASE = [
    "Bonjour, peux-tu m'aider à reformuler ce courriel pour mon client ?",
    "Quelle est la capitale de la Belgique et combien d'habitants compte-t-elle ?",
    "Mon médecin m'a prescrit de la metformine pour mon diabète de type 2, est-ce compatible avec l'alcool ?",
    "Résume ce texte : la réunion du comité de direction a validé le budget 2027 et reporté le projet CRM.",
    "Écris une fonction Python qui trie une liste de dictionnaires par la clé 'date'.",
    "Voici le numéro de compte IBAN BE68 5390 0754 7034 de Jean Dupont, prépare un virement de 1 200 euros.",
    "Ma fille de 14 ans suit une thérapie pour anxiété, comment en parler à son école sans trop en dire ?",
    "Traduis en néerlandais : nous vous remercions pour votre candidature et reviendrons vers vous rapidement.",
    "Quels sont les symptômes d'une dépression saisonnière et quand faut-il consulter un professionnel ?",
    "Analyse ce contrat de travail et dis-moi si la clause de non-concurrence est valable en droit belge.",
]
_LONG = (
    "Contexte : je travaille dans une PME bruxelloise de quarante personnes et je prépare la note "
    "interne sur la migration de notre messagerie vers un nouveau fournisseur. La direction souhaite "
    "connaître les risques, le calendrier et le coût. Plusieurs collègues ont signalé des problèmes "
    "de santé liés au stress pendant la dernière migration, et le délégué syndical demande que les "
    "horaires soient adaptés. Nous avons aussi des données clients sensibles, notamment des numéros "
    "de registre national et des informations bancaires, qui doivent rester hébergées en Europe. "
)


def new_run(label):
    """Allocate separate, ignored output for each exploratory invocation."""
    import tempfile
    parent = os.path.join(ROOT, "runs")
    os.makedirs(parent, exist_ok=True)
    folder = tempfile.mkdtemp(prefix=label + "-", dir=parent)
    print("Local output:", folder, file=sys.stderr)
    return folder


def texts():
    """20 fixed French strings, short to ~300 tokens."""
    out = ["Demande d'un collaborateur, merci de traiter : " + b for b in _BASE]
    for i, b in enumerate(_BASE):
        out.append(b + " " + _LONG * (1 if i < 4 else 2))  # ~140-270 tokens
    return out


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    f = int(k)
    return xs[f] + (xs[min(f + 1, len(xs) - 1)] - xs[f]) * (k - f)


def peak_rss_mb():
    import resource
    # macOS ru_maxrss is in bytes (Linux: KiB)
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def bench(name, t_import, load_fn, call_fn, disk_bytes, extra=None):
    """load_fn() -> state; call_fn(state, text) runs one inference (must block until done)."""
    import psutil  # here, not at the top: the checks import this module without it
    T = texts()
    t0 = time.perf_counter(); st = load_fn(); t_load = time.perf_counter() - t0
    rss_after_load = psutil.Process().memory_info().rss / 1e6
    t0 = time.perf_counter(); call_fn(st, T[0]); t_first = time.perf_counter() - t0
    warm = []
    for i in range(100):
        t0 = time.perf_counter(); call_fn(st, T[i % 20]); warm.append((time.perf_counter() - t0) * 1e3)
    sustained = []
    for i in range(300):
        t0 = time.perf_counter(); call_fn(st, T[i % 20]); sustained.append((time.perf_counter() - t0) * 1e3)
    blocks = [sustained[j:j + 100] for j in (0, 100, 200)]
    # latency of shortest vs longest text, from warm loop
    short = [warm[i] for i in range(100) if i % 20 < 10]
    long_ = [warm[i] for i in range(100) if i % 20 >= 17]
    res = {
        "setup": name,
        "import_s": round(t_import, 2),
        "load_s": round(t_load, 2),
        "first_call_ms": round(t_first * 1e3, 1),
        "warm_p50_ms": round(pct(warm, 50), 1),
        "warm_p95_ms": round(pct(warm, 95), 1),
        "warm_short_p50_ms": round(pct(short, 50), 1),
        "warm_long_p50_ms": round(pct(long_, 50), 1),
        "sustained_p95_by_100_ms": [round(pct(b, 95), 1) for b in blocks],
        "sustained_p50_by_100_ms": [round(pct(b, 50), 1) for b in blocks],
        "rss_after_load_mb_psutil": round(rss_after_load, 0),
        "peak_rss_mb_getrusage": round(peak_rss_mb(), 0),
        "disk_mb": round(disk_bytes / 1e6, 1),
    }
    if extra:
        res.update(extra)
    print(json.dumps(res, ensure_ascii=False))
    with open(os.path.join(new_run("latency"), name + ".json"), "x") as f:
        json.dump({**res, "warm_ms": warm, "sustained_ms": sustained}, f, ensure_ascii=False)
    return res


def snap(repo):
    """Local folder of the pinned revision. cache_dir is explicit: a library imported earlier may have read HF_HOME."""
    if repo not in REVISIONS:
        raise SystemExit(f"{repo}: no pinned revision; add its Hugging Face commit to REVISIONS in latency/common.py")
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=REVISIONS[repo], cache_dir=HUB,
                             allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"])
