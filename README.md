# Vaidh - local legal assistant (Applied AI assignment)

One Streamlit app: file import + OCR/NER (Task 1), Sparse/Dense/Hybrid search with cited answers and a small graph (Task 2),
a trained passage reranker (Task 3), payment comparison / claim checking / meeting-role model and minutes (Task 4),
client separation, caching and failure handling (Task 5). No paid API, no GPU, no login.

## IMPORTANT - what was and was not run in the submitted artifacts
The environment these results were produced in could not reach huggingface.co. Therefore:
| Component | Run here | What you must do for the final version |
|---|---|---|
| Dense search | **LSA stand-in** (TF-IDF + SVD 256-d), clearly labelled in the UI | `pip install sentence-transformers`, run with internet once: uses `BAAI/bge-small-en-v1.5` automatically (`VAIDH_DENSE_BACKEND=auto`) |
| Reranker | trained on the LSA-based dense feature | retrain after switching dense backend: `python scripts/train_reranker.py` |
| Meeting role model | **TF-IDF + logistic regression fallback** (NOT pretrained -> not assignment-compliant), macro-F1 0.757 | `python scripts/train_meeting_model.py --model distilbert-base-uncased --epochs 4` (HF code path smoke-tested offline with a tiny random BERT only; no real transformer result exists yet) |
All numbers below are from the stand-ins and must be regenerated. Do not present them as DistilBERT / bge results.

## Setup (tested on Linux, Python 3.13, 8 GB RAM, 2 CPUs)
```
unzip; cd Applied_AI_Student_Pack      # supplied data already in ./data (keep the pack's folder layout)
pip install -r requirements.txt
sudo apt install tesseract-ocr tesseract-ocr-hin poppler-utils
python scripts/build_relevance_pairs.py      # regenerates data_task3/relevance_pairs.jsonl (71 rows)   ~10 s
python scripts/train_reranker.py             # trains + selects on validation + freezes both models      ~1 min
python scripts/train_meeting_model.py --model distilbert-base-uncased --epochs 4   # ~20-40 min on CPU, needs HF download (~270 MB)
python scripts/eval_task1.py                 # CER + entity P/R/F1
python scripts/eval_search_rerank.py         # Sparse/Dense/Hybrid, graph on/off, rerank ablation, writes outputs/eval_search_rerank.json
python scripts/measure_perf.py               # Task 5 before/after
streamlit run app.py
```
First app start builds the sparse+dense indexes (~10 s with LSA; embedding 7,274 passages with bge-small is a few minutes on CPU) and caches them in `store/`.
**Reset the demo:** delete `store/` (registry, caches, index cache). The registry re-imports client files on start.
Failure simulation: `VAIDH_DISABLE_DENSE=1 streamlit run app.py` (dense unavailable -> labelled sparse-only result) or the buttons in tab 6.

## Layout
`vaidh/extract.py` native/OCR + corruption check, CER · `ner.py` rules + P/R/F1 · `registry.py` identity/versions/aliases ·
`corpus.py` passages with offsets · `search.py` BM25 / dense / RRF / filters / metrics · `graph.py` NetworkX graph + retrieval ·
`answer.py` cited extractive answer, petition question · `rerank.py` features + two objectives · `compare.py` dynamic payment extraction ·
`claims.py` claim checker · `meetings.py` role model + minutes · `service.py` client isolation, cache, diagnostics · `app.py` UI.
Data produced: `data_task3/relevance_pairs.jsonl`, `outputs/*.json(l)` (metrics, logs, predictions), `models/*.pkl`.

## Key design decisions / assumptions
* **Identity:** same SHA-256 in same scope => alias; same owner + same header (party + document type) but different bytes => new *version* of the same document (v2 of the reply); otherwise new document. Old versions never deleted; citations carry (document, version, offsets).
* **Passages:** sentence-aware packing, up to 180 words, 1-sentence overlap -> 7,274 passages, 0 offset mismatches (checked by `corpus.verify_offsets()`).
* **Hybrid:** reciprocal-rank fusion (k=60) of top-100 sparse and top-100 dense lists. Filters (court/date/type) are applied before ranking; records with *missing* metadata (statutes: no court/date) are excluded when that filter is active, and the UI reports how many.
* **Matching rule (Recall@5, MRR@5):** same document_id and same text_sha256; character overlap >= 50% of the shorter span; each reference counted once. Reference passages are never inserted into pools.
* **Q10:** question derived from the petition by rules (`answer.derive_petition_question`), fixed across methods.
* **Graph:** 12 public records (statute + 11 judgments); edges only when the judgment sentence names the Contract Act (unnamed "Section 74" is left unlinked); case-name links that match >1 record are flagged ambiguous and never traversed. Graph can add at most 2 passages below the base top-3.
* **Reranker:** 9 features (fixed embedding cosine + lexical) with a logistic scorer; the single ablation is *pointwise vs pairwise objective*. 71 rows / 12 questions / 6 train families; validation = 2 whole families (4 questions, 23 rows). Selection by validation MRR@5, then both retrained on all 71 rows and frozen.
* **Claim checker / comparison:** rules; `reference_status` and `review_example.json` are used only for scoring.
* **Meetings:** `distilbert-base-uncased` + new 12-way head (initial baseline = that head untrained/random), input = 2 previous spans + target span + next span, same for initial and fine-tuned. Class-weighted loss; best epoch chosen on dev macro-F1.

## Results (stand-in backends - regenerate!)
Search (10 cases, Recall@5 / MRR@5): Sparse 0.55/0.383, Dense(LSA) 0.65/0.420, Hybrid 0.55/0.420.
Graph (Q09,Q01,Q03, Hybrid): off 0.667/0.500, on 0.667/0.500 (unchanged).
Rerank (same 20-passage pool): Hybrid 0.55/0.42, pointwise 0.50/0.40, pairwise 0.65/0.47. Validation preferred *pointwise* (val MRR@5 1.0 vs 0.875) - public results disagree; the choice was not changed.
OCR CER (normalised): EN 0.000, HI 0.013. NER on 3 docs, 34 entities: P=R=F1=1.0 (optimistic, see limits). Claims 9/9, false-acceptance 0.
Meetings (fallback, not pretrained): macro-F1 0.015 (untrained baseline) -> 0.757 on public_eval (337 spans).
Task 5 (3 repeats x 10 cases): startup 9.2 s / 1136 MiB -> 1.6 s / 280 MiB with saved indexes; same Recall@5 0.55 / MRR@5 0.47; per-query time not improved (11 ms -> 14-19 ms, noise/unpickling overhead); repeated identical requests 0 ms with request memo.

## Limitations (honest list)
No real embedding model or transformer result yet (see top). Dense/graph gains could not be shown; the graph gave no change on 3 cases. 60-row reranker data is small; validation has 4 questions, so selection is noisy (and disagreed with the public result). Graph and NER rules are tuned on few examples. Judgment PDFs do not exist, so judgment sources open as supplied text with offsets. Claim rules were written while looking at the nine claims, so 9/9 over-states generalisation. Q10 in `measure_perf.py` uses an ASCII spelling of "certificate" (the PDF has a ligature) so its quality column differs slightly from `eval_search_rerank.json`.

## AI help / libraries
Code and drafts were produced with Claude (Anthropic) assistance; every relevance label was re-read against the passage text. Libraries: PyMuPDF, Tesseract, scikit-learn, NetworkX, Streamlit, rapidfuzz, (sentence-transformers, transformers, torch for the HF path).
