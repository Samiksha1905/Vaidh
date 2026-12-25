import json, hashlib, logging, tempfile, html
import streamlit as st, pandas as pd, fitz
from common import *
from t1 import extract, sha
from search import search, answer, petition_question
import claims
logging.basicConfig(filename="out/errors.log", level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
def J(n): return json.loads((OUT/n).read_text(encoding="utf-8")) if (OUT/n).exists() else None
 
matter = st.sidebar.selectbox("Client", ["matter-a", "matter-b"])
mdir = DATA/"matters"/matter   # the only private folder this session reads
tab = st.sidebar.radio("Screen", ["Documents", "Search", "Compare & claims", "Meeting", "Metrics"])
 
def highlight(text, a, b): st.markdown(f"<div style='white-space:pre-wrap'>{html.escape(text[max(0,a-1500):a])}<mark>{html.escape(text[a:b])}</mark>{html.escape(text[b:b+1500])}</div>", unsafe_allow_html=True)
def show_pdf(path, page=1, quote=None):
    pg = fitz.open(path)[page-1]
    if quote:
        for line in quote.split("\n"):
            for r in pg.search_for(line): pg.add_highlight_annot(r)
    st.image(pg.get_pixmap(dpi=110).tobytes("png"))
def show_passage(pid):
    doc, span = pid.rsplit(":", 1); a, b = map(int, span.split("-")); d = DOCS[doc]
    st.caption(f"{d['title']} | {d['court']} | {d['decision_date'] or 'date unknown'} | {pid}")
    for p in d["page_map"] or []:
        if p["offset_start"] <= a < p["offset_end"]:
            show_pdf(DATA/"raw_pdfs"/(doc.replace("-extract", "") + "_source_en.pdf"), p["page"])
    highlight(d["text"], a, b)
 
if tab == "Documents":
    up = st.file_uploader("Upload PDF")
    if up:
        try:
            h = hashlib.sha256(up.getvalue()).hexdigest()
            known = [p for p in list((DATA/"raw_pdfs").glob("*.pdf")) + list(mdir.glob("*.pdf")) if sha(p) == h]
            if known: st.info(f"Identical content to {known[0].name}")
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f: f.write(up.getvalue())
            text, how = extract(f.name, lang=st.selectbox("Language", ["eng", "hin"])); st.text_area(f"Extracted ({how})", text, height=300)
        except Exception as e:
            logging.exception("step=extract file=%s", up.name); st.error(f"Could not read {up.name} (step: extract): {type(e).__name__}. See out/errors.log.")
    reg = [r for r in J("registry.json") if r["owner"] in ("shared", matter)]
    r = st.selectbox("Processed file", reg, format_func=lambda r: f"{Path(r['file']).name} p{r['page']} [{r['owner']}]")
    c1, c2 = st.columns(2)
    with c2: st.text_area(f"Text ({r['method']})", r["text"], height=400)
    q = None
    if r["entities"]:
        e = st.radio("Entities (click to locate)", r["entities"], format_func=lambda e: f"{e['label']}: {e['text']}"); q = e["text"]; highlight(r["text"], e["start"], e["end"])
    with c1: show_pdf(r["file"], r["page"], q)
 
elif tab == "Search":
    if st.button("Use client A petition", disabled=matter != "matter-a"): st.session_state[f"q_{matter}"] = petition_question()
    q = st.text_input("Question", key=f"q_{matter}")   # per client, nothing carries over
    court = st.selectbox("Court", [None, "Supreme Court of India"]); dt = st.text_input("Decided on/before (YYYY-MM-DD)") or None
    dtype = st.selectbox("Type", [None, "judgment", "statutory_extract"])
    mode = st.radio("Method", ["hybrid", "sparse", "dense", "hybrid + reranker"], horizontal=True); use_graph = st.checkbox("Graph evidence")
    if q:
        f = dict(court=court, date_to=dt, dtype=dtype)
        if re.search(r"invoice|paid", q, re.I):
            st.subheader(f"From {matter} private files only")
            for p in sorted(mdir.glob("*.pdf")):
                for k, (v, s) in claims.payment(p).items():
                    if k != "status" and v != "missing": st.write(f"{p.name}: {k} = {v}. Source: “{s}”")
        hits = search(q, mode.split()[0], **f)
        if "reranker" in mode:
            from rerank import rerank; import hf
            name = J("rerank_train.json")["preferred"]; hits = rerank(q, hits, *hf.load(f"models/{name}", 1))
        if use_graph:
            import networkx as nx, graph
            G = nx.read_gml(OUT/"graph.gml"); hits2, paths = graph.graph_search(G, q, **f)
            if paths: hits = hits2; st.json(paths[:3])
            else: st.info("Graph adds no evidence for this question.")
        ans = answer(q, hits) if hits else []
        st.subheader("Answer")
        if not ans: st.warning("The supplied sources are insufficient to answer this.")
        for a in ans:
            st.write(("⚠️ may limit the claim: " if a["limiting"] else "") + a["sentence"])
            with st.expander(f"source {a['source']}"): show_passage(a["source"])
        st.subheader("Ranked passages")
        for n, h in enumerate(hits[:5], 1):
            with st.expander(f"{n}. {DOCS[h['doc']]['title']}"): show_passage(h["id"])
 
elif tab == "Compare & claims":
    if matter != "matter-a": st.info("No petition/reply pair for this client."); st.stop()
    reply = st.selectbox("Reply in use", ["response_v1.pdf", "response_v2.pdf"])
    cols = st.columns(2); vals = []
    for col, (who, fn) in zip(cols, [("Petitioner says", "petition.pdf"), ("Respondent says", reply)]):
        v = claims.payment(mdir/fn); vals.append(v)
        with col:
            st.subheader(f"{who} ({fn})")
            for k, (val, sent) in v.items():
                st.write(f"**{k}**: {val}")
                if sent:
                    with st.expander("evidence, page 1"): st.write(sent); show_pdf(mdir/fn, 1, sent)
    for k in vals[0]:
        a, b = vals[0][k][0], vals[1][k][0]
        if "missing" not in (a, b) and a != b: st.error(f"Disagreement on {k}: {a} vs {b}")
    st.subheader("Old citation")
    if st.button("Open original reply passage (28 March)"):
        if reply == "response_v2.pdf": st.warning("A newer copy (response_v2.pdf) exists. Showing the original as cited.")
        show_pdf(mdir/"response_v1.pdf", 1, "28 March 2026")
    st.subheader("Claim checks"); acc, rows = claims.run(); st.dataframe(pd.DataFrame(rows)); st.write("Accuracy", acc)
    st.write(pd.DataFrame(rows)["decision"].value_counts().reindex(["supported", "unsupported", "needs review"], fill_value=0))
    ev = {c["claim_id"]: c for c in jl(DATA/"references/claim_checks.jsonl")}
    cid = st.selectbox("Open cited evidence", list(ev)); e = ev[cid]["cited_evidence"]
    if cid == "C07": st.warning("Other client's file: not shown.")
    elif "source_file" in e: show_pdf(ROOT/e["source_file"], e["page"], e["exact_text"])
    else: show_passage(f"{e['document_id']}:{e['offset_start']}-{e['offset_end']}")
 
elif tab == "Meeting":
    if matter != "matter-a": st.info("No meeting for this client."); st.stop()
    text = (DATA/"meetings/client_a_meeting.txt").read_text(encoding="utf-8")
    items = J("minutes_matter-a.json")
    if not items:
        if not Path("models/roles/config.json").exists():
            st.error("Role model not trained yet (step: meeting). Run: python roles.py"); st.stop()
        from roles import minutes
        minutes(); items = J("minutes_matter-a.json")
    for role in dict.fromkeys(i["role"] for i in items):
        if role == "OTHER": continue
        st.subheader(role)
        for i in (x for x in items if x["role"] == role):
            extra = f" | owner: {i['owner']} | deadline: {i['deadline']}" if "owner" in i else ""
            with st.expander(f"{i['speaker']}: {i['text']}{extra} {i.get('flag', '')}"): highlight(text, *i["offsets"])
 
else:
    names = ["ocr_cer", "ner", "coverage", "search_eval", "graph_eval", "rerank_train", "rerank_eval", "claims", "roles_eval", "bench"]
    if matter != "matter-a": names = [n for n in names if n not in ("claims", "roles_eval")]   # contain A's text
    for n in names:
        if J(n+".json") is not None: st.subheader(n); st.json(J(n+".json"), expanded=False)
    if Path("pairs.csv").exists(): st.subheader("checked pairs"); st.dataframe(pd.read_csv("pairs.csv"))
    if J("bench.json"): st.subheader("Before/after"); st.table(pd.DataFrame(J("bench.json")).T)
    if J("search_eval.json"): st.subheader("Search scores"); st.table(pd.DataFrame(J("search_eval.json")["avg"]).T)
    if J("graph_eval.json"): st.subheader("Graph off/on"); st.table(pd.DataFrame([{"q": x["q"], **{f"off {k}": v for k, v in x["off"].items()}, **{f"on {k}": v for k, v in x["on"].items()}} for x in J("graph_eval.json")]))