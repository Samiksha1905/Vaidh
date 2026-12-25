# Vaidh - technical report (2 pages)
**What was built.** One Streamlit app over the supplied pack: extraction/OCR/NER and a versioned client registry (T1); BM25, dense and RRF-hybrid search over all 244 records / 1,000,000 words (7,274 passages with offsets), cited extractive answers and a 12-record NetworkX graph (T2); a trained passage reranker (T3); dynamic payment comparison, a claim checker and a role classifier with source-linked minutes (T4); client scoping, caching and failure diagnostics (T5).

**Critical status.** The build sandbox could not reach Hugging Face. Dense search therefore used an LSA stand-in (not bge-small) and the meeting model used a TF-IDF fallback (not pretrained). The pretrained code paths exist (`search.Dense backend 'st'`, `meetings.HFRoleModel/train_hf`, smoke-tested only with a random tiny BERT) but **no real transformer result is reported**. All figures below come from the stand-ins.

**T1.** Native extraction is tried first; a corruption score (Devanagari vowel-sign heuristics) rejected the Hindi statute p.2 text (score 0.60) and OCR (Tesseract hin) was used. Synthetic scans via OCR: CER (NFC + whitespace-collapsed) EN 0.000, HI 0.013; the negation (NOT / नहीं) and every number survived. Error: Hindi OCR read "OCR-2026-004" as "000२-2026-004". NER (rules): 34 entities in 3 documents, P=R=F1=1.0 - optimistic because the list was written from the same documents the rules were tuned on. Registry: identical SHA-256 -> alias (Hindi duplicate recognised), same owner + header -> new version (v2), v1 stays openable with a "newer copy exists" banner.

**T2.** Hybrid = RRF(k=60) of the top-100 sparse and dense lists, filters applied first. Ten cases, matching rule = same document + text hash + >=50% overlap of the shorter span:

| method | Recall@5 | MRR@5 |
|---|---|---|
| Sparse (BM25) | 0.55 | 0.383 |
| Dense (LSA stand-in) | 0.65 | 0.420 |
| Hybrid | 0.55 | 0.420 |

Hybrid did not beat dense on recall; with a weak dense model RRF cannot add much. Q01/Q02/Q06 return no reference in the top 5 for any method (known positives are not exhaustive, so some misses may be valid answers). Date filter check: for Q01 an unfiltered top-5 contains a 2015 decision that the 2005 cut-off removes. Graph (Q09, Q01, Q03): Recall@5 0.667 -> 0.667 and MRR@5 0.500 -> 0.500; it added passages (e.g. Maula Bux `sc-7e4e483983b04ca5#0014` for Q01) but none overlapped a reference, so scores did not change. Negative result, kept.

**T3.** 71 hand-checked rows (25 relevant, 30 hard negatives, 16 easy negatives), 12 questions, 6 train case families, none sharing a 10-word shingle with a public reference (code check in `build_relevance_pairs.py`, 0 rejected). Validation = two whole families (4 questions, 23 rows). Ablation: pointwise vs pairwise objective, all else equal. Validation MRR@5: pointwise 1.00, pairwise 0.875, so *pointwise* was preferred. Both were retrained on all 71 rows and frozen. Public (same 20-passage pool): Hybrid 0.55/0.42, pointwise 0.50/0.40, pairwise 0.65/0.47. The validation choice lost on public data; with 4 validation questions this is noise-level and I did not switch.

**T4.** Fields are extracted from the selected document text (petition: partial, INR 80,000, date *missing* -> `value=None, status='missing'`; reply v1: 28 March, v2: 30 March) and their offsets match the reference. Claim checker: 9/9 correct, 0 false acceptances, C03 supported vs C04 unsupported with only the evidence changed, C07 blocked before the text is read. Rules were written while looking at these nine claims, so this overstates generalisation. Meeting roles (fallback, 337 public_eval spans): macro-F1 0.015 (untrained baseline) -> 0.757; weakest DOCUMENT_STATUS 0.29, DECISION 0.59, FACT 0.59. Minutes keep unassigned owners/deadlines as "not stated" and route tentative proposals away from actions. Revised/cancelled-decision handling is implemented but not exercised by Client A's transcript.

**T5.** Optimisation tried: persist built indexes + per-request memo. 10 cases x 3 repeats, same machine: startup 9.2 s -> 1.6 s, peak RSS 1136 -> 280 MiB, Recall@5/MRR@5 unchanged (0.55/0.47). Mean per-query time did not improve (about 11 ms -> 14-19 ms); memo makes repeats 0 ms. Kept for startup/RAM. Caches are keyed by client + active document hashes, so switching A -> B or v1 -> v2 cannot reuse an answer. Growth: indexing/embedding would slow first; a GPU helps embedding and neural reranking, not BM25.

**Unfinished.** Real bge-small and DistilBERT runs; retraining the reranker on real embeddings; larger validation set; Hindi scan ID error.
