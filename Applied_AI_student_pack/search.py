import sys, pickle, functools, numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from common import *
EMB = os.getenv("EMB", "sentence-transformers/all-MiniLM-L6-v2")

def build():
    C = chunks(); m = SentenceTransformer(EMB)
    V = m.encode([c["text"] for c in C], batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    pickle.dump((C, np.asarray(V)), open(OUT/"index.pkl", "wb"))
    save("coverage.json", {"records": len({c["doc"] for c in C}), "words": sum(d["word_count"] for d in DOCS.values()), "passages": len(C)})

@functools.lru_cache(1)
def load():
    C, V = pickle.load(open(OUT/"index.pkl", "rb"))
    return C, V, BM25Okapi([toks(c["text"]) for c in C]), SentenceTransformer(EMB)

def search(q, mode="hybrid", k=20, court=None, date_to=None, dtype=None):
    C, V, bm, m = load()
    ok = [i for i, c in enumerate(C) if allowed(c["doc"], court, date_to, dtype)]
    def order(s): return sorted(ok, key=lambda i: -s[i])[:100]
    sp = bm.get_scores(toks(q)); de = V @ m.encode(q, normalize_embeddings=True)
    if mode == "sparse": ids, sc = order(sp), sp
    elif mode == "dense": ids, sc = order(de), de
    else:  # reciprocal rank fusion
        sc = {}
        for lst in (order(sp), order(de)):
            for r, i in enumerate(lst): sc[i] = sc.get(i, 0) + 1/(60+r+1)
        ids = sorted(sc, key=sc.get, reverse=True)
    return [dict(C[i], score=float(sc[i]), cos=float(de[i])) for i in ids[:k]]

def petition_question():
    from t1 import extract
    t = " ".join(extract(DATA/"matters/matter-a/petition.pdf")[0].split()).replace("ﬁ", "fi")
    m = re.search(r"requests research on (whether .*?)\.", t, re.I)
    return (m[1][0].upper()+m[1][1:]+"?") if m else None

def answer(q, hits, n=4):
    """Extractive answer: most similar sentences from the top passages, each with its source."""
    m = load()[3]
    S = [(s.strip(), h) for h in hits[:8] for s in re.split(r"(?<=[.?!])\s+(?=[A-Z])", h["text"]) if 60 < len(s) < 500]
    if not S or max(h["cos"] for h in hits[:8]) < .35: return []
    V = m.encode([s for s, _ in S], normalize_embeddings=True); sim = V @ m.encode(q, normalize_embeddings=True)
    against = re.compile(r"cannot|not entitled|barred|estopped|accord and satisfaction|no longer|precluded", re.I)
    picked = []
    for i in np.argsort(-sim):
        if all(float(V[i] @ V[j]) < .85 for j in picked): picked.append(i)
        if len(picked) == n: break
    lim = [i for i in np.argsort(-sim) if against.search(S[i][0]) and i not in picked]
    if lim and not any(against.search(S[i][0]) for i in picked): picked.append(lim[0])
    return [dict(sentence=S[i][0], source=S[i][1]["id"], limiting=bool(against.search(S[i][0]))) for i in picked]

if __name__ == "__main__":
    if not (OUT/"index.pkl").exists() or "build" in sys.argv: build()
    qp = petition_question(); rows = []
    for q in QUERIES:
        text = qp if q["input_type"] == "petition" else q["question"]
        for mode in ("sparse", "dense", "hybrid"):
            hits = search(text, mode, **filters(q))
            rows.append(dict(q=q["query_id"], mode=mode, top=[h["id"] for h in hits[:5]], **metrics(hits, REFS[q["query_id"]])))
    avg = {m: {k: round(float(np.mean([r[k] for r in rows if r["mode"] == m])), 3) for k in ("recall@5", "mrr@5")} for m in ("sparse", "dense", "hybrid")}
    save("search_eval.json", {"avg": avg, "rows": rows}); print(avg)
