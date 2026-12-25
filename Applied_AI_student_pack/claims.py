from common import *
from t1 import extract

def clean(t): return " ".join(t.replace("ﬁ", "fi").split())
AMT = r"INR [\d,]+"; DATE = r"\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) \d{4}"

def payment(path):
    t = clean(extract(path)[0]); S = re.split(r"(?<=\.)\s+", t)
    out = {"status": ("missing", ""), "amount": ("missing", ""), "date": ("missing", "")}
    for s in S:
        low = s.lower()
        if out["status"][0] == "missing":
            if "remains unpaid" in low or "partially paid" in low: out["status"] = ("partially paid", s)
            elif "completed in full" in low or "paid in full" in low: out["status"] = ("fully paid", s)
        a = re.search(rf"(?:received(?: only)? ({AMT})|({AMT}) was paid)", s, re.I)
        if a and out["amount"][0] == "missing":
            out["amount"] = (a[1] or a[2], s)
            d = re.search(DATE, s)        # only the date in the payment sentence itself
            if d: out["date"] = (d[0], s)
    return out

def check(claim, ev, matter="matter-a"):
    src = ev.get("source_file", "")
    if "/matters/" in src and f"/matters/{matter}/" not in src:
        return "unsupported", "Evidence belongs to another matter; content withheld."
    c, e = clean(claim).lower(), clean(ev["exact_text"]).lower()
    for w in ("court found", "establishes", "agree"):
        if w in c and w not in e: return "unsupported", f"Claim says '{w}'; the passage does not show that."
    miss = [x for x in re.findall(f"(?:{AMT}|{DATE})", claim, re.I) if x.lower() not in e]
    if miss: return "unsupported", f"Not in cited passage: {', '.join(miss)}"
    a, b = set(toks(c)), set(toks(e)); overlap = len(a & b)/len(a)
    if overlap >= .4 and ("not" in a) == ("not" in b): return "supported", "Amounts/dates and wording match; this is a party's assertion, not proof."
    return "needs review", f"Low or ambiguous word overlap ({overlap:.0%})."

def run():
    rows = []
    for r in jl(DATA/"references/claim_checks.jsonl"):
        got, why = check(r["claim"], r["cited_evidence"], r["matter_id"])
        want = "supported" if r["reference_status"].startswith("supported") else "unsupported"
        rows.append(dict(id=r["claim_id"], decision=got, expected=want, reason=why))
    acc = sum(r["decision"] == r["expected"] for r in rows)/len(rows)
    save("claims.json", {"accuracy": acc, "rows": rows}); return acc, rows

if __name__ == "__main__":
    for f in ("petition", "response_v1", "response_v2"):
        print(f, {k: v[0] for k, v in payment(DATA/f"matters/matter-a/{f}.pdf").items()})
    acc, rows = run()
    for r in rows: print(r["id"], r["decision"], r["expected"])
    print("accuracy", acc)
