import numpy as np, torch
from common import *
import hf
BASE = "distilbert-base-uncased"; M = DATA/"meetings"
LABELS = "FACT LEGAL_REFERENCE LEGAL_INTERPRETATION DOCUMENT_STATUS ACTION_ITEM DECISION RECOMMENDATION OPEN_QUESTION RISK SCHEDULED_EVENT DEADLINE OTHER".split()

def inputs(S):   # span + previous two spans as context
    return [(f"{s['speaker']}: {s['text']}", " ".join(f"{p['speaker']}: {p['text']}" for p in S[max(0, i-2):i])) for i, s in enumerate(S)]

def data(split):
    X, y = [], []
    for mt in jl(M/f"{split}.jsonl"):
        X += inputs(mt["spans"]); y += [LABELS.index(s["label"]) for s in mt["spans"]]
    return X, y

def scores(y, p):
    per = {}
    for i, l in enumerate(LABELS):
        tp = sum(a == i and b == i for a, b in zip(y, p)); fp = sum(a != i and b == i for a, b in zip(y, p)); fn = sum(a == i and b != i for a, b in zip(y, p))
        per[l] = dict(precision=tp/(tp+fp) if tp+fp else 0, recall=tp/(tp+fn) if tp+fn else 0, f1=2*tp/(2*tp+fp+fn) if tp else 0, support=tp+fn)
    return {"macro_f1": float(np.mean([v["f1"] for v in per.values()])), "per_class": per}

def pred(tok, m, X): return hf.predict(tok, m, X, 160).argmax(1).tolist()

def train(epochs=4):
    Xt, yt = data("train"); Xd, yd = data("dev"); Xe, ye = data("public_eval")
    tok, m = hf.load(BASE, 12); init = pred(tok, m, Xe); opt = torch.optim.AdamW(m.parameters(), lr=3e-5); best = -1; hist = []
    for ep in range(1, epochs+1):
        loss = hf.train_epoch(tok, m, opt, Xt, yt, 160, seed=ep); f = scores(yd, pred(tok, m, Xd))["macro_f1"]
        hist.append(dict(epoch=ep, loss=loss, dev_f1=f)); print(hist[-1])
        if f > best: best = f; m.save_pretrained("models/roles"); tok.save_pretrained("models/roles")
    tok, m = hf.load("models/roles", 12); tuned = pred(tok, m, Xe)
    save("roles_eval.json", {"log": hist, "initial": scores(ye, init), "tuned": scores(ye, tuned),
         "predictions": [dict(text=x[0], gold=LABELS[a], initial=LABELS[b], tuned=LABELS[c]) for x, a, b, c in zip(Xe, ye, init, tuned)]})
    print("initial", scores(ye, init)["macro_f1"], "tuned", scores(ye, tuned)["macro_f1"])

DATE = r"\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December)(?: \d{4})?"
def minutes(file="client_a_meeting.txt"):
    S = next(x for x in jl(M/"public_eval.jsonl") if x["source_file"].endswith(file))["spans"]
    tok, m = hf.load("models/roles", 12); items = []
    for i, (s, l) in enumerate(zip(S, pred(tok, m, inputs(S)))):
        it = dict(role=LABELS[l], speaker=s["speaker"], text=s["text"], turn=s["turn_id"], offsets=[s["offset_start"], s["offset_end"]])
        if it["role"] == "ACTION_ITEM":
            who = re.match(r"([A-Z]\w+), please", s["text"])
            it["owner"] = who[1] if who else s["speaker"] if re.search(r"\bI (will|accept)\b", s["text"]) else "not stated"
            same = " ".join(x["text"] for x in S[i:i+2] if x["turn_id"] == s["turn_id"])
            d = re.search(rf"by ({DATE})", same); it["deadline"] = d[1] if d else "not stated"
        if re.search(r"not (?:agreed|authori[sz]ed)|cancel|withdr[ae]w|not a commitment|suggestion for discussion", s["text"], re.I):
            it["flag"] = "(revises/limits an earlier proposal: not an active task)"
        items.append(it)
    save("minutes_matter-a.json", items)

if __name__ == "__main__":
    train(); minutes()
