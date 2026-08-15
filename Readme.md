# RAGScore

A lightweight RAG retrieval evaluation framework focused on measuring and improving retrieval quality.

## Version 1

### Pipeline

```text# LLM Retrieval and Evaluation Framework

A hybrid RAG pipeline for fake-news verification — chunk and index a news dataset, retrieve evidence for a claim with hybrid semantic + keyword search, rigorously evaluate retrieval quality, then combine that evidence with live web search and hand it to an LLM for a final REAL / FAKE / UNVERIFIED verdict.

Runs end to end with no paid API dependency — local embeddings, local vector store, free web search, and local LLM generation.

```
Dataset (WELFake, stratified sample)
        ↓
Token-aware chunking (BGE tokenizer, 400 tokens / 80 overlap)
        ↓
BGE-base-en-v1.5 embeddings (768-dim, query-instruction prefix)
        ↓
Milvus Lite vector index (HNSW, cosine metric)
        ↓
Hybrid retrieval: top-20 semantic → rerank (semantic + keyword) → top-5
        ↓
Retrieval evaluation: Hit Rate@5 against held-out ground truth
        ↓
Web search evidence (DuckDuckGo, combined with top-5 DB evidence)
        ↓
LLM classification: REAL / FAKE / UNVERIFIED verdict with reasoning
```

---

## Repository structure

```
├── Version1/   # Baseline: FAISS + MiniLM, semantic-only retrieval
├── Version2/   # Milvus + BGE-base, hybrid rerank, evaluation, web search, LLM classification
└── Readme.md
```

---

## Version 1 — Baseline

Establishes the foundation: a working, evaluated semantic retrieval pipeline.

**Pipeline**
```
Dataset → Document Processing → Token-Aware Chunking → MiniLM Embeddings
→ FAISS Vector Store → Top-k Retrieval → Multi-Signal Retrieval Evaluation
```

**Tools:** Python, LangChain, Sentence Transformers (`all-MiniLM-L6-v2`), FAISS, Pandas, NumPy

**What it established:**
- Reproducible document processing on the [WELFake](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) dataset
- CPU-based semantic retrieval with persistent FAISS indexing
- Ground-truth retrieval evaluation and top-k retrieval analysis
- A first multi-signal retrieval scoring approach

---

## Version 2 — Hybrid retrieval, evaluation, and verification

Version 2 rebuilds the retrieval core and extends the pipeline past retrieval into an actual verification loop.

| Area | Version 1 | Version 2 |
|---|---|---|
| Vector store | FAISS | Milvus Lite |
| Embedding model | `all-MiniLM-L6-v2` (384-dim) | `BAAI/bge-base-en-v1.5` (768-dim) |
| Retrieval strategy | Semantic search only, direct top-K | Retrieve top-20 (semantic) → rerank with hybrid (semantic + keyword) → top-5 |
| Evaluation | Semantic similarity score only | Hybrid ensemble score, measured with Hit Rate@5 |
| External evidence | None | Live web search (DuckDuckGo) alongside retrieval |
| Final output | Ranked chunks only | LLM-generated verdict with reasoning |

### Vector store: FAISS → Milvus Lite

Indexing runs on `pymilvus.MilvusClient` against a local Milvus Lite file, with an explicit schema (`chunk_id`, `chunk_text`, `article_id`, `title`, `label`) instead of a metadata structure kept in sync with FAISS index positions by hand. The collection uses an HNSW index with a COSINE metric, and Milvus Lite shares its API with full Milvus — so the same code can point at a server deployment later without a rewrite.

### Embedding model: MiniLM → BGE-base

Chunks are embedded with `BAAI/bge-base-en-v1.5` (768 dimensions), which separates near-duplicate or closely related chunks better than MiniLM's 384 dimensions — useful given how much of WELFake covers overlapping political and news topics — and scores higher on standard retrieval benchmarks. Because BGE is an asymmetric retriever, queries are encoded with the instruction prefix `"Represent this sentence for searching relevant passages: {query}"`.

### Retrieval: hybrid retrieve-then-rerank

Version 1 ranked purely by embedding similarity. Version 2 pulls the top-20 candidates by semantic similarity, then reranks those 20 with a hybrid ensemble score before keeping the top-5:

```python
ensemble_score = 0.6 * semantic_score + 0.4 * keyword_score
```

- `semantic_score` — Milvus COSINE distance, rescaled from `[-1, 1]` to `[0, 1]`
- `keyword_score` — TF-IDF cosine similarity between query and chunk, capturing exact names, numbers, and specific claims that embeddings alone can miss

This lets a chunk with strong keyword overlap surface into the final set even when it wasn't the single closest embedding match. Casting the net to 20 before reranking gives the keyword signal enough candidates to actually move the ranking.

### Evaluation methodology

- **No ground-truth leakage:** `article_id` is excluded from the ranking signal entirely — it's used only after ranking, to check whether the correct article landed in the top-5. Hit Rate@5 is a genuine post-hoc measurement, not something the scoring function could see in advance.
- **Reproducible sampling:** evaluation runs on a fixed 10% random sample (`random.seed(42)`) of the eval pool, so results are reproducible run to run.
- **Confidence metrics for open queries:** synthetic queries without a known ground-truth `article_id` aren't forced into a fake hit/miss — they get `top1_ensemble_score` and `mean_ensemble_score` instead.

**Results** (10% sample, 362 of 3,628 eval queries):

```
Ground-truth queries  : 359
Ground-truth hits     : 305
Hit Rate@5             : 0.8496
Open queries           : 3
```

**305 of 359 ground-truth queries (84.96%)** retrieved the correct source article within the top-5 reranked results.

> **Caveat:** the same articles that generate eval queries are also indexed in Milvus, so a query chunk and its correct-answer chunk can be near-duplicates. 84.96% is best read as an upper bound on this indexed set, not a number that would hold on genuinely unseen news.

### Web search and LLM classification — no paid API required

The final stage combines retrieval with live external evidence and a local LLM verdict:

- **Web search** uses the [`ddgs`](https://pypi.org/project/ddgs/) (DuckDuckGo) library — no API key, no billing, no rate-limit negotiation.
- **LLM classification** runs on a locally loaded model via `.generate()`, not a hosted API call. The top-5 reranked chunks and DuckDuckGo results are combined into one evidence set and passed to the model, which returns a verdict (REAL / FAKE / UNVERIFIED) with a short reasoned explanation.

**Worked example:**

> **Claim:** "GOOD MORNING AMERICA Travels All The Way To Melania Trump's Homeland Of Slovenia To Trash Her [VIDEO]"
>
> **Verdict:** REAL — "The evidence provided includes a verified article from Reuters about Melania Trump's background in Slovenia, and multiple videos from Good Morning America that cover Melania Trump's life and career, including her time in Slovenia. These sources provide factual information about Melania Trump's life and do not appear to be sensationalized or inaccurate."

> **Caveat:** the DB evidence carries the dataset's own ground-truth label, so given the self-retrieval effect above, the LLM is often shown labels for near-identical articles rather than reasoning from fully independent evidence. The DuckDuckGo results are the only genuinely independent signal in the final verdict — worth keeping in mind when interpreting classification accuracy.

### Tools used (Version 2)

- Python, PyTorch
- Sentence Transformers (`BAAI/bge-base-en-v1.5`)
- Milvus Lite (`pymilvus`)
- LangChain text splitters, Hugging Face `transformers` (tokenizer)
- scikit-learn (TF-IDF, cosine similarity)
- `ddgs` (DuckDuckGo search)
- Pandas, NumPy

---

## Dataset

[WELFake Dataset](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) — ~72k labeled real/fake news articles, stratified 50% sampled and split 90/10 into an indexed pool and a held-out evaluation pool, plus 20 hand-written synthetic queries for additional retrieval probing.

---

## Roadmap

- [ ] Attribute the retrieval gain: isolate the contribution of BGE embeddings vs. the top-20→top-5 rerank
- [ ] Reduce self-retrieval inflation — evaluate against a held-out set with less overlap with the index
- [ ] Tighten the classification prompt to describe DB and web evidence formats separately, rather than one shared format
- [ ] Structured verdict parsing (regex/schema) instead of raw decoded text
- [ ] Interactive demo and retrieval comparison across configurations

---

## License

No license specified yet.
Dataset
   ↓
Document Processing
   ↓
Token-Aware Chunking
   ↓
MiniLM Embeddings
   ↓
FAISS Vector Store
   ↓
Top-k Retrieval
   ↓
Multi-Signal Retrieval Evaluation
```

### Tools Used

* Python
* LangChain
* Sentence Transformers
* `all-MiniLM-L6-v2`
* FAISS
* Pandas
* NumPy

### Version 1 Goals

The first version establishes the foundation for:

* Reproducible document processing
* CPU-based semantic retrieval
* Persistent FAISS indexing
* Ground-truth retrieval evaluation
* Top-k retrieval analysis
* Custom multi-signal retrieval scoring

### Planned Improvements — Version 2

* Hybrid retrieval using BM25 + dense retrieval
* Retrieval reranking
* More robust retrieval metrics
* Query-level evaluation
* RAG answer generation
* LLM-based evaluation
* Interactive RAG demonstration
* Retrieval comparison across different approaches
