import fitz, pytesseract, hashlib, re, unicodedata
from collections import Counter
from PIL import Image
from common import *

def ocr(page, lang):
    p = page.get_pixmap(dpi=300)
    return pytesseract.image_to_string(Image.frombytes("RGB", (p.width, p.height), p.samples), lang=lang)

def extract(path, page=1, lang="eng", method="auto"):
    pg = fitz.open(path)[page-1]
    text = pg.get_text()
    if method == "ocr" or (method == "auto" and (len(text.strip()) < 40 or lang == "hin")):
        return ocr(pg, lang), "ocr"
    return text, "native"

MONTH = "January|February|March|April|May|June|July|August|September|October|November|December"
NER = {"AMOUNT": r"(?:INR|Rs\.?|₹)\s?[\d,]+(?:\.\d+)?", "DATE": rf"\b\d{{1,2}}\s(?:{MONTH})\s\d{{4}}\b",
       "LAW": r"\bSection\s\d+[A-Z]?\b", "REFERENCE": r"\b(?:PO|INV|TXN|OCR)-[A-Z0-9-]+\b",
       "ORG": r"\b(?:[A-Z][a-z]+\s)+(?:Components|Assemblies|Trading|Devices)\b"}
def entities(text):
    return [dict(label=k, text=m[0], start=m.start(), end=m.end()) for k, r in NER.items() for m in re.finditer(r, text)]

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def norm(s): return " ".join(unicodedata.normalize("NFC", s).split())
def cer(pred, ref):
    a, b = norm(pred), norm(ref); row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j]+1, row[j-1]+1, prev+(x != y))
    return row[-1]/len(b)

if __name__ == "__main__":
    R = DATA/"raw_pdfs"; M = DATA/"matters"
    jobs = [(R/"statute-contract_source_en.pdf",31,"eng","shared"), (R/"statute_contract_source_hi.pdf",2,"hin","shared"),
            (R/"controlled_ocr_en_scan.pdf",1,"eng","shared"), (R/"controlled_ocr_hi_scan.pdf",1,"hin","shared")]
    jobs += [(p,1,"eng",p.parent.name) for p in sorted(M.glob("*/*.pdf"))]
    reg = []
    for path, page, lang, owner in jobs:
        text, how = extract(path, page, lang)
        reg.append(dict(file=str(path), page=page, owner=owner, sha256=sha(path), method=how,
                        native=fitz.open(path)[page-1].get_text(), text=text, entities=entities(text)))
        print(path.name, how, len(text), "chars")
    save("registry.json", reg)
    gold = {Path(g["path"]).name: g["reference_text"] for g in jl(DATA/"references/ocr_ground_truth.jsonl")}
    res = {Path(r["file"]).name: cer(r["text"], gold[Path(r["file"]).name]) for r in reg if Path(r["file"]).name in gold}
    save("ocr_cer.json", res); print("CER", res)
    print("duplicate identical:", sha(R/"statute_contract_source_hi.pdf") == sha(R/"statute_contract_source_hi_duplicate.pdf"))
    # NER check: verify GOLD yourself against petition.pdf
    GOLD = [("AMOUNT","INR 480,000"),("AMOUNT","INR 80,000"),("AMOUNT","INR 400,000"),("AMOUNT","INR 80,000"),
            ("DATE","12 February 2026"),("DATE","15 March 2026"),("DATE","29 March 2026"),("REFERENCE","PO-2026-17"),
            ("REFERENCE","INV-2026-017"),("ORG","Aster Components"),("ORG","Horizon Assemblies")]
    pred = Counter((e["label"], norm(e["text"])) for r in reg if r["file"].endswith("petition.pdf") for e in r["entities"])
    tp = sum((pred & Counter(GOLD)).values()); p, rc = tp/sum(pred.values()), tp/len(GOLD)
    save("ner.json", {"n": len(GOLD), "precision": p, "recall": rc, "f1": 2*p*rc/(p+rc)}); print("NER", p, rc)

