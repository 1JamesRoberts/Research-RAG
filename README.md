# ResearchRAG

A Python learning project for searching scientific papers and building answers with verifiable citations. The goal is to compare dense retrieval, hybrid retrieval, and reranking on the same paper corpus.

## Current progress

The notebooks build the indexes and compare dense, BM25, and hybrid retrieval. A Markdown experiment compares three ways of chunking the same pages for dense retrieval. The standalone benchmark also compares cross-encoder reranking.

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

The script loads the saved indexes, prints per-question results, and reports Hits@3 and MRR@10. Pass `--latency` to also report latency percentiles. All four methods search the same 254 chunks with 30 words of overlap. Hits@3 counts questions whose first three results contain a full-evidence chunk. MRR@10 averages the reciprocal of the first full-evidence rank, with zero for questions that miss the top ten.

Hybrid takes up to 10 candidates each from dense retrieval and BM25, then fuses their rankings with RRF (`k=60`). The benchmark keeps up to 20 unique fused candidates (`HYBRID_POOL_K = 20`) and scores the full pool with MiniLM before evaluating the reranked output. The Hits@3 cutoff and fused pool depth are set in [experiment/config.py](experiment/config.py).

| Retrieval method | Dev Hits@3 | Dev MRR@10 | Held-out Hits@3 | Held-out MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 8/11 | 0.7532 | 4/5 | 0.6000 |
| BM25 | 10/11 | 0.8409 | 4/5 | 0.6000 |
| Hybrid RRF | 10/11 | 0.8160 | 4/5 | 0.6000 |
| Hybrid RRF + MiniLM reranking | 11/11 | 1.0000 | 4/5 | 0.8000 |

For `dev-10`, either PDF page 18 or 19 supplies the evidence. The page 19 passage ranked 7th after fusion and 1st after reranking. The page 18 passage moved from 12th to 2nd. Reranking preserved all 10 existing hybrid hits. In the earlier notebook comparison, dense retrieval without overlap (224 chunks) scored 5/11. These results cover 11 development questions, including five chosen to test chunk boundaries.

### Held-out pilot

Run the five new questions, labeled directly from the same two PDFs, with the same retrieval settings:

```bash
uv run python experiment/run_benchmark.py --split held-out
```

Reranking placed the evidence first for four of the five held-out questions. All four methods missed `held-out-05` within the top ten. It asks about the sequence lengths and motivation in Nemotron 3 Super's long-context training. Each latency category has 25 measured samples on this split when run with `--latency`.

### Retrieval latency

The benchmark loads the models and indexes before timing, then runs one warm-up pass and five measured passes (`REPEAT = 5`). Each stage has 55 per-query samples across the 11 development questions. Combined latency sums hybrid retrieval and reranking for each query before computing the median (p50) and 95th percentile (p95). The script prints the embedding device, reranker device, and PyTorch thread count.

| Run | Timed stage | p50 (ms) | p95 (ms) |
| --- | --- | ---: | ---: |
| CPU, 4 PyTorch threads | Hybrid retrieval | 14.00 | 16.60 |
| CPU, 4 PyTorch threads | Reranking | 231.91 | 372.45 |
| CPU, 4 PyTorch threads | Hybrid + reranking | 247.55 | 386.29 |
| Local MPS run | Hybrid + reranking | 89.36 | 128.19 |

## Run the Markdown chunking experiment

Open [03_recursive_chuking.ipynb](experiment/03_recursive_chuking.ipynb) in the JupyterLab session launched from `experiment/`. Run the setup and function-definition cells, then run the two cells under **Test** to build and query the three Markdown collections. The evaluation cell reports both splits and prints the first full-evidence rank within the top 10 for each question.

All three methods use Markdown extracted from the same two PDFs, a 150-word limit per chunk, zero overlap, and the same BGE embedding model and cosine search. The [benchmark labels](experiment/test_benchmark.py) give word offsets into each Markdown page. The evaluator uses those labels with `evidence_format="markdown"`.

| Markdown chunking | Chunks | Dev Hits@3 | Dev MRR@10 | Held-out Hits@3 | Held-out MRR@10 | Held-out evidence coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed window | 224 | 5/11 | 0.4242 | 3/5 | 0.3333 | 3/5 |
| Sentence-recursive | 238 | 7/11 | 0.5584 | 3/5 | 0.3667 | 4/5 |
| Heading-aware | 289 | 11/11 | 0.7879 | 2/5 | 0.5000 | 5/5 |

Hits@3 counts questions with a full-evidence chunk in the first three results. MRR@10 averages the reciprocal of the first full-evidence rank across questions. A rank-4 hit contributes 0.25, and a query without full evidence in the first ten results contributes zero. Evidence coverage counts questions with at least one full-evidence chunk anywhere in the collection.

Heading-aware chunking led on both development metrics and on held-out MRR@10. On the held-out split, it returned full evidence at rank one for two questions and at rank four for `held-out-01` and `held-out-02`. Those rank-four results count toward MRR@10. Fixed-window and sentence-recursive chunking each had one more held-out hit within the top three.

## Project layout

```text
src/researchrag/ingest.py                 # PDF page extraction and chunking
src/researchrag/retrieval.py              # Shared search, reranking, and collection validation
experiment/01_dense-baseline experiment.ipynb
experiment/02_overlap+hybrid search experiment.ipynb
experiment/03_recursive_chuking.ipynb       # Markdown chunking comparison
experiment/run_benchmark.py               # Standalone retrieval benchmark
experiment/config.py                      # Model IDs and benchmark cutoffs
experiment/test_benchmark.py              # Development and held-out questions and evidence spans
data/                                   # Local PDFs and Chroma and BM25 indexes (ignored)
```

## Next steps

- Add a runnable CLI and offline tests.
- Expand the held-out set and report Recall@5 and p50/p95 retrieval latency across retrieval methods.
- Add optional grounded answers with citation validation, followed by optional Hermes integration.
