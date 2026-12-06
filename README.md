# ResearchRAG

A Python learning project for searching scientific papers and building answers with verifiable citations. The goal is to compare dense retrieval, hybrid retrieval, and reranking on the same paper corpus.

## Current progress

The notebooks build the indexes and compare dense, BM25, and hybrid retrieval. The standalone benchmark also compares cross-encoder reranking.

- **PyMuPDF** to extract text with PDF page numbers.
- **150-word chunks** that stay within PDF pages. The initial baseline uses no overlap, and the retrieval comparison uses 30 words of overlap.
- **Sentence Transformers** (`BAAI/bge-small-en-v1.5`) to embed passages and queries.
- **Chroma** to store embeddings locally and search by cosine similarity.
- **BM25S** with Lucene scoring for keyword search, and **reciprocal rank fusion (RRF)** to combine dense and BM25 rankings.
- **MiniLM** (`cross-encoder/ms-marco-MiniLM-L6-v2`) to score question–passage pairs and rerank the fused candidates.

Results include passage text, paper ID, PDF page, chunk ID, and retrieval score.

This is an early prototype. The CLI, automated test suite, and answer generation are still planned.

## Setup

Requirements: Python 3.12+ and [uv](https://docs.astral.sh/uv/).

From the repository root:

```bash
uv sync
uv pip install -e .
mkdir -p data/papers
```

Add your own copies of the PDFs used by the baseline notebook:

```text
data/papers/nemotron3super.pdf
data/papers/attention_is_all_you_need.pdf
```

PDFs and generated indexes are local. Use papers you are permitted to access and process. The embedding and reranker models download on first use.

## Run the baseline

Launch JupyterLab from the experiment directory so the notebook's relative paths resolve correctly:

```bash
cd experiment
uv run --with jupyterlab --with ipykernel jupyter lab
```

Open `01_dense-baseline experiment.ipynb` and run the cells in order. The notebook extracts and chunks both papers, stores embeddings in `data/`, and runs search examples. Its final benchmark section compares the top-three results from Chroma and exhaustive cosine search.

The baseline checks top-three paper and page matches on seven development questions.

## Run the overlap and hybrid experiment

After running the baseline, open `02_overlap+hybrid search experiment.ipynb` in the same JupyterLab session. The experiment looks up the zero-overlap collection as `normal_150`, while the baseline notebook creates it as `collection`. If your index only has `collection`, use that name in both baseline lookup cells of the second notebook. Then run the cells in order.

The experiment creates a separate Chroma collection, `overlap_150_30`, and builds BM25 over the same 254 chunks. It runs the 11 questions in `experiment/test_benchmark.py`. A hit requires one of the top three chunks to match the labeled paper and PDF page and contain the full evidence word range.

The notebook saves the BM25 index and its ordered `chunk_ids.json` together under `data/bm25/bm25_overlap_150_30/`. BM25 and hybrid search can reuse those files and fetch passages from the existing Chroma collection without extracting the PDFs or rebuilding the chunk list. Rebuild the saved index and ID list together when the corpus, chunking, or tokenizer changes.

## Run the standalone benchmark

Once the notebooks have saved the overlap Chroma collection and BM25 index, run this from the project root:

```bash
uv run python experiment/run_benchmark.py
```

The script loads the saved indexes, prints per-question results once during warm-up, and reports one overall quality summary followed by latency percentiles. All four methods use the same 254 overlap chunks and evaluation cutoff (`EVAL_K = 3`). Hybrid takes up to 10 candidates each from dense retrieval and BM25, then fuses their rankings with RRF (`k=60`). The benchmark keeps up to 20 unique fused candidates (`HYBRID_POOL_K = 20`), evaluates the first three as the hybrid baseline, and scores the full pool with MiniLM before taking the reranked top three. Both cutoff settings are in [experiment/config.py](experiment/config.py).

| Retrieval method | Full evidence hits at 3 |
| --- | ---: |
| Dense | 8/11 |
| BM25 | 10/11 |
| Hybrid RRF | 10/11 |
| Hybrid RRF + MiniLM reranking | 11/11 |

For `dev-10`, either PDF page 18 or 19 supplies the evidence. The page 19 passage ranked 7th after fusion and 1st after reranking. The page 18 passage moved from 12th to 2nd. Reranking preserved all 10 existing hybrid hits. In the earlier notebook comparison, dense retrieval without overlap (224 chunks) scored 5/11. These results cover 11 development questions, including five chosen to test chunk boundaries.

### Held-out pilot

Run the five new questions, labeled directly from the same two PDFs, with the same retrieval settings:

```bash
uv run python experiment/run_benchmark.py --split held-out
```

Dense, BM25, hybrid, and hybrid with reranking each scored 4/5 full-evidence hits at 3. All four missed `held-out-05`, which asks about the sequence lengths and motivation in Nemotron 3 Super's long-context training. Each latency category has 25 measured samples on this split.

### Retrieval latency

The benchmark loads the models and indexes before timing, then runs one warm-up pass and five measured passes (`REPEAT = 5`). Each stage has 55 per-query samples across the 11 development questions. Combined latency sums hybrid retrieval and reranking for each query before computing the median (p50) and 95th percentile (p95). The script prints the embedding device, reranker device, and PyTorch thread count.

| Run | Timed stage | p50 (ms) | p95 (ms) |
| --- | --- | ---: | ---: |
| CPU, 4 PyTorch threads | Hybrid retrieval | 14.00 | 16.60 |
| CPU, 4 PyTorch threads | Reranking | 231.91 | 372.45 |
| CPU, 4 PyTorch threads | Hybrid + reranking | 247.55 | 386.29 |
| Local MPS run | Hybrid + reranking | 89.36 | 128.19 |

## Project layout

```text
src/researchrag/ingest.py                 # PDF page extraction and chunking
src/researchrag/retrieval.py              # Shared search, reranking, and collection validation
experiment/01_dense-baseline experiment.ipynb
experiment/02_overlap+hybrid search experiment.ipynb
experiment/run_benchmark.py               # Standalone retrieval benchmark
experiment/config.py                      # Model IDs and benchmark cutoffs
experiment/test_benchmark.py              # Development and held-out questions and evidence spans
data/                                   # Local PDFs and Chroma and BM25 indexes (ignored)
```

## Next steps

- Add a runnable CLI and offline tests.
- Expand the held-out set and report Recall@5, MRR@10, and p50/p95 retrieval latency.
- Add optional grounded answers with citation validation, followed by optional Hermes integration.
