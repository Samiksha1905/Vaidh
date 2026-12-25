import networkx as nx
from common import *
from search import search, load
STAT = {"contract": "statute-contract-extract", "arbitration": "statute-arbitration-extract"}
IDS = ["Q01", "Q04", "Q09"]

def graph_docs():
    ids = list(STAT.values())[:1]
    for q in IDS: ids += [r["document_id"] for r in REFS[q]]
    for q in QUERIES:
        if q["query_id"] in IDS: ids += [h["doc"] for h in search(q["question"], **filters(q))]
    return list(dict.fromkeys(ids))[:13]

def sections(text):
    for m in re.finditer(r"\b(?:Section|S\.|s\.)\s?(\d+)", text):
        near = text[max(0, m.start()-150):m.end()+150].lower()
        acts = [a for a in STAT if a+" act" in near]
        if len(acts) == 1: yield f"{acts[0]}:s{m[1]}", m.start()   # skip ambiguous / unnamed Act

def build():
    G = nx.DiGraph(); docs = graph_docs()
    for d in docs:
        t = DOCS[d]["text"]
        if d in STAT.values():
            act = next(a for a, i in STAT.items() if i == d)
            for m in re.finditer(r"(?m)^[ \t]*(?:\d\[)?(\d{2,3})\.\s+[A-Z][^—]{5,250}—", t):
                G.add_edge(f"{act}:s{m[1]}", d, rel="set_out_in", pos=m.start(), support=t[m.start():m.start()+300])
        else:
            for sec, pos in sections(t):
                if not G.has_edge(d, sec): G.add_edge(d, sec, rel="mentions", pos=pos, support=t[max(0, pos-150):pos+200])
    nx.write_gml(G, OUT/"graph.gml"); save("graph_docs.json", docs)
    return G

def expand(G, q, base, **f):
    C = load()[0]; secs = {f"contract:s{n}" for n in re.findall(r"Section (\d+)", q)}
    for h in base[:5]:
        if h["doc"] in G: secs |= set(G.successors(h["doc"]))
    secs = sorted(secs, key=lambda s: s.split(":s")[1] not in q)
    extra, paths = [], []
    for s in secs:
        if s not in G: continue
        for a, b, e in list(G.out_edges(s, data=True)) + list(G.in_edges(s, data=True)):
            doc = b if a == s else a
            if not allowed(doc, **f): continue
            c = next(c for c in C if c["doc"] == doc and c["start"] <= e["pos"] < c["end"])
            if c["id"] not in [x["id"] for x in extra]:
                extra.append(dict(c, cos=.5)); paths.append(dict(section=s, doc=doc, rel=e["rel"], support=e["support"], passage=c["id"]))
    return extra, paths

def graph_search(G, q, **f):
    base = search(q, **f); extra, paths = expand(G, q, base, **f)
    ids = {h["id"] for h in base[:4]}
    add = [c for c in extra if c["id"] not in ids][:1]     # slot 5 reserved for graph evidence
    out = base[:4] + add + [h for h in base[4:] if h["id"] not in {c["id"] for c in add}]
    return out, paths

if __name__ == "__main__":
    G = build(); res = []
    for q in QUERIES:
        if q["query_id"] in IDS:
            off = search(q["question"], **filters(q)); on, paths = graph_search(G, q["question"], **filters(q))
            res.append(dict(q=q["query_id"], off=metrics(off, REFS[q["query_id"]]), on=metrics(on, REFS[q["query_id"]]), paths=paths[:3]))
            print(q["query_id"], res[-1]["off"], res[-1]["on"])
    save("graph_eval.json", res); print(G.number_of_nodes(), "nodes", G.number_of_edges(), "edges")
