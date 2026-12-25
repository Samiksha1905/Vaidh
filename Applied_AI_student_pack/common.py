import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import json, re, hashlib, os
from pathlib import Path
ROOT = Path(os.getenv("PACK", "Applied_AI_Student_Pack")); DATA = ROOT/"data"; OUT = Path("out"); OUT.mkdir(exist_ok=True)
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
def save(name, obj): (OUT/name).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
def toks(s): return re.findall(r"\w+", s.lower())
DOCS = {d["document_id"]: d for d in jl(DATA/"clean_corpus/documents.jsonl")}
SPLIT = {r["document_id"]: r for r in jl(DATA/"clean_corpus/splits.jsonl")}

def chunks(size=180, step=150):
    out = []
    for i, d in DOCS.items():
        w = [m.span() for m in re.finditer(r"\S+", d["text"])]
        for s in range(0, len(w), step):
            part = w[s:s+size]; a, b = part[0][0], part[-1][1]
            out.append(dict(id=f"{i}:{a}-{b}", doc=i, start=a, end=b, text=d["text"][a:b]))
            if s+size >= len(w): break
    return out

def allowed(doc, court=None, date_to=None, dtype=None):
    d = DOCS[doc]
    if court and d["court"] != court: return False
    if date_to and (not d["decision_date"] or d["decision_date"] > date_to): return False
    return not dtype or d["document_type"] == dtype

def metrics(ranked, refs, k=5):
    """A passage is a hit if it covers >=50% of a reference span in the same document."""
    found, mrr = set(), 0.0
    for pos, c in enumerate(ranked[:k], 1):
        hit = {n for n, r in enumerate(refs) if r["document_id"] == c["doc"] and
               min(c["end"], r["offset_end"]) - max(c["start"], r["offset_start"]) >= .5*(r["offset_end"]-r["offset_start"])}
        if hit and not mrr: mrr = 1/pos
        found |= hit
    return {"recall@5": len(found)/len(refs), "mrr@5": mrr}

QUERIES = jl(DATA/"evaluation/retrieval_queries.jsonl")
REFS = {r["query_id"]: r["relevant_passages"] for r in jl(DATA/"evaluation/retrieval_reference_passages.jsonl")}
def filters(q): return dict(court=q["court"], date_to=q["decision_date_to"], dtype=q.get("document_type"))
