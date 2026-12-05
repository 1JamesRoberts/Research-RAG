# ResearchRAG

A Python learning project for searching scientific papers and building answers with verifiable citations. The goal is to compare dense retrieval, hybrid retrieval, and reranking on the same paper corpus.

## Current progress

The notebook prototype compares dense, BM25, and hybrid retrieval. It uses:

- **PyMuPDF** to extract text with PDF page numbers.
- **150-word chunks** that stay within PDF pages. The initial baseline uses no overlap, and the retrieval comparison uses 30 words of overlap.
- **Sentence Transformers** (`BAAI/bge-small-en-v1.5`) to embed passages and queries.
- **Chroma** to store embeddings locally and search by cosine similarity.
- **BM25S** with Lucene scoring for keyword search, and **reciprocal rank fusion (RRF)** to combine dense and BM25 rankings.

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

PDFs and generated indexes are local and are not included in this repository. Use papers you are permitted to access and process. The embedding model downloads on first use.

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

| Retrieval method | Full evidence hits at 3 |
| --- | ---: |
| Dense without overlap (224 chunks) | 5/11 |
| Dense with 30-word overlap (254 chunks) | 8/11 |
| BM25 on the overlap chunks | 10/11 |
| Hybrid RRF on the overlap chunks | 10/11 |

Hybrid used up to 10 candidates per retriever, RRF `k=60`, and a final cutoff of 3. BM25 and hybrid both missed `dev-10` at that cutoff. Its evidence ranked 7th in BM25 and 12th after fusion. These are development results. Five questions were chosen to test chunk boundaries, and no held-out evaluation has been run.

## Run the standalone benchmark

Once the notebooks have saved the overlap Chroma collection and BM25 index, run this from the project root:

```bash
uv run python experiment/run_benchmark.py
```

The script loads the saved indexes and reports per-question results and full evidence hits at 3. The expected totals are dense 8/11, BM25 10/11, and hybrid 10/11.

## Project layout

```text
src/researchrag/ingest.py                 # PDF page extraction and chunking
src/researchrag/retrieval.py              # Shared search and collection validation
experiment/01_dense-baseline experiment.ipynb
experiment/02_overlap+hybrid search experiment.ipynb
experiment/run_benchmark.py               # Standalone retrieval benchmark
experiment/test_benchmark.py              # Development questions and evidence spans
data/                                   # Local PDFs and Chroma index (ignored)
```

## Next steps

- Move reusable retrieval functions from the notebook into the Python package.
- Add a runnable CLI, offline tests, and a reproducible benchmark.
- Add cross-encoder reranking and report retrieval quality and latency.
- Add optional grounded answers with citation validation, followed by optional Hermes integration.
