import sys, csv, random, zlib, numpy as np, torch
from rank_bm25 import BM25Okapi
from common import *
import hf
BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QS = [
 "Can a tenant be evicted for not paying rent on time?",
 "When can a court order specific performance of an agreement to sell land?",
 "Is an employee entitled to a hearing before being dismissed from service?",
 "How is market value decided when land is acquired by the government?",
 "When can delay in filing an appeal be condoned for sufficient cause?",
 "Can a High Court entertain a writ petition when an alternative remedy exists?",
 "What makes a dying declaration reliable evidence?",
 "When can bail be cancelled after it has been granted?",
 "Is an insurer liable to pay compensation when the driver had no valid licence?",
 "When is a sales tax exemption notification interpreted strictly?",
 "Can seniority be counted from the date of temporary or ad hoc appointment?",
 "When may an appellate court reverse an order of acquittal?"]
VAL_Q = {"q10", "q11", "q12"}

def candidates():
    banned = [" ".join(r["exact_text"].split())[i:i+80] for v in REFS.values() for r in v for i in range(0, max(1, len(r["exact_text"])-80), 80)]
    C = [c for c in chunks() if SPLIT[c["doc"]]["split"] == "train" and not any(b in " ".join(c["text"].split()) for b in banned)]
    pool = lambda c: zlib.crc32(SPLIT[c["doc"]]["case_family_id"].encode()) % 4 == 0   # True = validation families
    idx = {v: [c for c in C if pool(c) == v] for v in (True, False)}
    bm = {v: BM25Okapi([toks(c["text"]) for c in idx[v]]) for v in idx}
    with open("pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow("question_id split question document_id family start end passage label reason".split())
        for n, q in enumerate(QS, 1):
            qid = f"q{n:02}"; v = qid in VAL_Q; s = bm[v].get_scores(toks(q)); seen = {}
            for i in np.argsort(-s):
                c = idx[v][i]
                if seen.get(c["doc"], 0) < 2:
                    seen[c["doc"]] = seen.get(c["doc"], 0)+1
                    w.writerow([qid, "val" if v else "train", q, c["doc"], SPLIT[c["doc"]]["case_family_id"], c["start"], c["end"], c["text"], "", ""])
                if sum(seen.values()) == 6: break
    print("Now open pairs.csv and fill label (1/0) and reason for every row.")

def read():
    R = list(csv.DictReader(open("pairs.csv", encoding="utf-8-sig")))
    assert len(R) >= 60 and all(r["label"] in ("0", "1") and r["reason"] for r in R), "label + reason needed on every row"
    for q in {r["question_id"] for r in R}:
        assert {r["label"] for r in R if r["question_id"] == q} == {"0", "1"}, f"{q} needs both 0 and 1"
    pub = {d for d, s in SPLIT.items() if s["split"] == "public_eval"} | {r["document_id"] for v in REFS.values() for r in v}
    assert not any(r["document_id"] in pub for r in R), "public evaluation leakage"
    return R

def val_mrr(tok, m, V):
    out = []
    for q in sorted({r["question_id"] for r in V}):
        rows = [r for r in V if r["question_id"] == q]
        order = np.argsort(-hf.predict(tok, m, [(r["question"], r["passage"]) for r in rows])[:, 0].numpy())
        out.append(next((1/(p+1) for p, i in enumerate(order[:5]) if rows[i]["label"] == "1"), 0))
    return float(np.mean(out))

def train():
    R = read(); V = [r for r in R if r["split"] == "val"]; T = [r for r in R if r["split"] == "train"]
    rnd = random.Random(0); others = [c for c in chunks() if SPLIT[c["doc"]]["split"] == "train" and c["doc"] not in {r["document_id"] for r in R}]
    # ablation: BM25 hard negatives vs random negatives, everything else fixed
    B = [r if r["label"] == "1" else dict(r, passage=rnd.choice(others)["text"]) for r in T]
    log = {}
    for name, data in (("hard_neg", T), ("random_neg", B)):
        X = [(r["question"], r["passage"]) for r in data]; y = [int(r["label"]) for r in data]
        tok, m = hf.load(BASE, 1); opt = torch.optim.AdamW(m.parameters(), lr=2e-5); hist = []
        for ep in range(1, 4):
            loss = hf.train_epoch(tok, m, opt, X, y, seed=ep)
            hist.append(dict(epoch=ep, loss=loss, val_mrr=val_mrr(tok, m, V))); print(name, hist[-1])
        best = max(hist, key=lambda h: h["val_mrr"])
        tok, m = hf.load(BASE, 1); opt = torch.optim.AdamW(m.parameters(), lr=2e-5)
        for ep in range(1, best["epoch"]+1): hf.train_epoch(tok, m, opt, X, y, seed=ep)
        m.save_pretrained(f"models/{name}"); tok.save_pretrained(f"models/{name}"); log[name] = dict(history=hist, best=best)
    log["preferred"] = max(("hard_neg", "random_neg"), key=lambda n: log[n]["best"]["val_mrr"]); save("rerank_train.json", log)

def rerank(q, hits, tok, m):
    s = hf.predict(tok, m, [(q, h["text"]) for h in hits])[:, 0].numpy()
    return [dict(hits[i], rr=float(s[i])) for i in np.argsort(-s)]

def evaluate():
    from search import search, petition_question
    M = {n: hf.load(f"models/{n}", 1) for n in ("hard_neg", "random_neg")}; rows = []; qp = petition_question()
    for q in QUERIES:
        text = qp if q["input_type"] == "petition" else q["question"]; pool = search(text, k=20, **filters(q))
        for n, res in [("hybrid", pool)] + [(n, rerank(text, pool, *tm)) for n, tm in M.items()]:
            rows.append(dict(q=q["query_id"], system=n, top=[h["id"] for h in res[:5]], **metrics(res, REFS[q["query_id"]])))
    avg = {n: {k: round(float(np.mean([r[k] for r in rows if r["system"] == n])), 3) for k in ("recall@5", "mrr@5")} for n in ("hybrid", "hard_neg", "random_neg")}
    save("rerank_eval.json", {"avg": avg, "rows": rows}); print(avg)

if __name__ == "__main__":
    {"candidates": candidates, "train": train, "eval": evaluate}[sys.argv[1]]()
