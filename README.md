# ResearchRAG

A Python learning project for searching scientific papers and building answers with verifiable citations. The goal is to compare dense retrieval, hybrid retrieval, and reranking on the same paper corpus.

## Current progress

The notebooks build the indexes and compare dense, BM25, and hybrid retrieval. A Markdown experiment compares three ways of chunking the same pages for dense retrieval. The `evaluate` command also compares cross-encoder reranking. The `answer` command and grounded-answer notebook use a llama.cpp model to answer questions with citations to reranked passages.

- **PyMuPDF** to extract text with PDF page numbers.
- **150-word chunks** that stay within PDF pages. The initial baseline uses no overlap, and the retrieval comparison uses 30 words of overlap.
- **Sentence Transformers** (`BAAI/bge-small-en-v1.5`) to embed passages and queries.
- **Chroma** to store embeddings locally and search by cosine similarity.
- **BM25S** with Lucene scoring for keyword search, and **reciprocal rank fusion (RRF)** to combine dense and BM25 rankings.
- **MiniLM** (`cross-encoder/ms-marco-MiniLM-L6-v2`) to score question–passage pairs and rerank the fused candidates.

Results include passage text, paper ID, PDF page, chunk ID, and retrieval score.

This is an early prototype. The offline test for grounded answering runs with `uv run python -m pytest`. The retrieval benchmark runs without a generation server or API credentials.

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

## Run the retrieval benchmark

Once the notebooks have saved the overlap Chroma collection and BM25 index, run this from the project root:

```bash
uv run python -m researchrag.cli evaluate
```

The command defaults to the development split. It loads the saved indexes, prints per-question results, and reports Hits@3 and MRR@10. Pass `--latency` to also report latency percentiles. All four methods search the same 254 chunks with 30 words of overlap. Hits@3 counts questions whose first three results contain a full-evidence chunk. MRR@10 averages the reciprocal of the first full-evidence rank, with zero for questions that miss the top ten.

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
uv run python -m researchrag.cli evaluate --split held-out
```

Reranking placed the evidence first for four of the five held-out questions. All four methods missed `held-out-05` within the top ten. It asks about the sequence lengths and motivation in Nemotron 3 Super's long-context training. Each latency category has 25 measured samples on this split when run with `--latency`.

### Retrieval latency

The benchmark loads the models and indexes before timing, then runs one warm-up pass and five measured passes (`REPEAT = 5`). Each stage has 55 per-query samples across the 11 development questions. Combined latency sums hybrid retrieval and reranking for each query before computing the median (p50) and 95th percentile (p95). The command prints the embedding device, reranker device, and PyTorch thread count.

| Run | Timed stage | p50 (ms) | p95 (ms) |
| --- | --- | ---: | ---: |
| CPU, 4 PyTorch threads | Hybrid retrieval | 14.00 | 16.60 |
| CPU, 4 PyTorch threads | Reranking | 231.91 | 372.45 |
| CPU, 4 PyTorch threads | Hybrid + reranking | 247.55 | 386.29 |
| Local MPS run | Hybrid + reranking | 89.36 | 128.19 |

### Benchmark the 13-paper corpus

The local benchmark at `data/benchmark/research-papers-v1.json` compares retrieval over a fixed corpus of 13 papers. The file records the source PDFs and their SHA-256 checksums, along with standalone questions, reference answers, 1-based PDF pages, and evidence word spans. Each paper contributes one development question and one held-out question. Each split also has one abstention case for answer evaluation.

From the repository root, run the development split against the matching Chroma and BM25 indexes:

```bash
uv run python -m researchrag.cli evaluate \
  --benchmark-file data/benchmark/research-papers-v1.json \
  --db-path data/indexes/research-papers-v1 \
  --collection research_papers_v1 \
  --split dev
```

Use `--split held-out` for reporting after tuning on the development questions. The evaluator prints each method's first evidence rank and scores the 13 answerable questions in the selected split. The abstention case has no evidence rank and is reserved for answer evaluation. To reproduce the index, ingest the 13 PDFs listed in the benchmark file using fixed 150-word chunks with 30 words of overlap.

#### Held-out results for v1.1

The December 17, 2026 run used `research_papers_v1` with `--split held-out --latency`. Retrieval scores cover 13 answerable questions. Each timed stage has 65 samples from five measured passes over those questions.

| Retrieval method | Hits@3 | MRR@10 |
| --- | ---: | ---: |
| BM25 | 9/13 | 0.6846 |
| Dense | 9/13 | 0.5538 |
| Hybrid | 10/13 | 0.6585 |
| Hybrid + MiniLM | 10/13 | 0.5841 |

| Timed stage | Samples | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: |
| Hybrid retrieval | 65 | 9.21 | 14.01 |
| MiniLM reranking | 65 | 83.86 | 124.73 |
| Hybrid + MiniLM | 65 | 94.58 | 133.61 |

BM25 led on MRR@10. Adding MiniLM to hybrid retrieval yielded the same 10 top-three hits, lowered MRR@10 by 0.0745, and added 85.37 ms to median latency.

#### Held-out latency comparison for v1.2

On December 17, 2026, the two configurations ran sequentially on ARM64 macOS with CPU inference and four PyTorch threads. Both used the same 13 papers, 13 scored questions, and plain-text evidence labels. Each run warmed up once, then collected 65 timing samples per stage over five measured passes.

| Configuration | Hits@3 | MRR@10 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Fixed windows + hybrid | 10/13 | 0.6585 | 13.39 | 16.53 |
| Plain-text recursive + hybrid + MiniLM | 11/13 | 0.6930 | 296.00 | 463.91 |

Plain-text recursive chunking with MiniLM retrieved top-three evidence for one more question and added 282.61 ms to median retrieval latency. The fixed-window row times hybrid search. The recursive row includes hybrid search and reranking.

To reproduce the run, use the benchmark command above with `--split held-out --latency --evidence-format plain`. For the recursive run, set `--db-path data/indexes/research-papers-recursive-v1` and `--collection research_papers_recursive_v1`. The local report at `data/benchmark/research-papers-v1.2-held-out-latency.txt` records both commands, per-question ranks, and stage timings.

## Run the Markdown chunking experiment

Open [03_recursive_chuking.ipynb](experiment/03_recursive_chuking.ipynb) in the JupyterLab session launched from `experiment/`. Run the setup and function-definition cells, then run the two cells under **Test** to build and query the five Markdown collections. The evaluation cell reports both splits and prints the first full-evidence rank within the top 10 for each question.

All runs use Markdown extracted from the same two PDFs, a 150-word limit per chunk, and the same BGE embedding model and cosine search. The evaluator reads the [Markdown evidence spans](experiment/test_benchmark.py) with `evidence_format="markdown"`. In the overlap runs, each new chunk can repeat up to 30 words within its page or heading section, depending on how much room is available.

| Recursive chunking | Overlap | Chunks | Dev Hits@3 | Dev MRR@10 | Held-out Hits@3 | Held-out MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heading-free | 0 | 254 | 10/11 | 0.7727 | 4/5 | 0.7000 |
| Heading-free | Up to 30 | 301 | 10/11 | 0.8333 | 4/5 | 0.4333 |
| Enforced heading boundaries | 0 | 287 | 11/11 | 0.8030 | 3/5 | 0.6500 |
| Enforced heading boundaries | Up to 30 | 320 | 9/11 | 0.7630 | 4/5 | 0.6000 |
| Optional heading splits | 0 | 256 | 11/11 | 0.9091 | 4/5 | 0.7000 |

The heading-free and enforced runs share the same paragraph, sentence, and word fallback rules. Enforced boundaries prevent chunks from crossing a heading. Optional headings add a heading rule for oversized pieces and allow adjacent pieces to merge across headings.

With zero overlap, optional headings led on development MRR@10 and tied the heading-free baseline on both held-out metrics, with two more indexed chunks. Adding overlap lowered held-out MRR@10 in both tested pairs. The five held-out questions form a pilot. Use fresh questions to compare the heading-free baseline with optional headings.

### Earlier chunking pilot

The initial experiment used zero overlap and compared fixed windows, sentence-recursive chunking, and an earlier heading-aware implementation on the same Markdown pages.

| Markdown chunking | Chunks | Dev Hits@3 | Dev MRR@10 | Held-out Hits@3 | Held-out MRR@10 | Held-out evidence coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed window | 224 | 5/11 | 0.4242 | 3/5 | 0.3333 | 3/5 |
| Sentence-recursive | 238 | 7/11 | 0.5584 | 3/5 | 0.3667 | 4/5 |
| Heading-aware | 289 | 11/11 | 0.7879 | 2/5 | 0.5000 | 5/5 |

Hits@3 counts questions with a full-evidence chunk in the first three results. MRR@10 averages the reciprocal of the first full-evidence rank across questions. A rank-4 hit contributes 0.25, and a query without full evidence in the first ten results contributes zero. Evidence coverage counts questions with at least one full-evidence chunk anywhere in the collection.

## Run the grounded-answer notebook

Open [04_call_LLM.ipynb](experiment/04_call_LLM.ipynb) from JupyterLab launched in `experiment/`. The notebook uses the plain-text `overlap_150_30` Chroma collection under `data/` and the matching BM25 index and ordered `chunk_ids.json` under `data/bm25/bm25_overlap_150_30/`. Build these with the overlap and hybrid experiment above if needed. The notebook should print **254** for both the Chroma chunk count and the BM25 ID count.

Start a [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) with a chat-capable GGUF model. In the notebook's **Call LLM** cell, configure the OpenAI Python client's base URL to point to your server's `/v1` endpoint and set the model ID to the model served there. Restart the kernel and run all cells.

1. The notebook runs hybrid retrieval for `dev-10` with up to 10 candidates per retriever and up to 20 fused candidates. MiniLM keeps the top three and the notebook labels them `P1`–`P3`, preserving each excerpt's paper ID, PDF page, and chunk ID.
2. The model answers from those passages. The citation check resolves the cited IDs to their sources and flags IDs absent from the supplied passages. In the saved run, the answer explains how per-conversation normalization reduces the influence of long outputs. `P1` resolves to Nemotron 3 Super PDF page 19, and `P2` resolves to page 18. Read the cited text to check that it supports the corresponding claim.
3. The abstention check asks for GPT-4's training cost in USD using the same passages. In the saved run, the model said the evidence was insufficient and gave no dollar estimate.

## Ingest and search a PDF

From the repository root, build a separate Chroma collection and its matching BM25 index from one PDF. This example uses the Attention Is All You Need PDF from setup and saves its indexes under `data/indexes/attention/`.

```bash
uv run python -m researchrag.cli ingest \
  --file-path data/papers/attention_is_all_you_need.pdf \
  --db-path data/indexes/attention \
  --collection attention-demo

uv run python -m researchrag.cli search \
  --question "How does scaled dot-product attention compute attention weights?" \
  --mode hybrid \
  --db-path data/indexes/attention \
  --collection attention-demo
```

Use the same `--db-path` and `--collection` for both commands. Ingestion uses page-local, 150-word chunks with zero overlap by default. Running the ingest command again for the same PDF and settings keeps the same chunk IDs. To run `answer` against this index, pass it the same two options.

## Search from the CLI

From the repository root, run `search` against the saved plain-text indexes from the overlap and hybrid experiment. The command returns up to three ranked excerpts with paper IDs, 1-based PDF pages, and chunk IDs. It runs without a generation server or API credentials.

```bash
uv run python -m researchrag.cli search \
  --question "What normalization does Nemotron 3 Super switch to in Stage 2 of supervised fine-tuning, and why?" \
  --mode hybrid
```

| Mode | Ranking |
| --- | --- |
| `dense` | Embedding similarity in Chroma |
| `bm25` | BM25 keyword relevance |
| `hybrid` | Reciprocal rank fusion of dense and BM25 results |
| `reranked` (default) | Hybrid candidates reranked by the MiniLM cross-encoder |

## Run the grounded-answer CLI

Use the same plain-text Chroma and BM25 indexes as the notebook. From the repository root, run the command below with your llama.cpp server's `/v1` URL and the model ID it serves.

```bash
uv run python -m researchrag.cli answer \
  --question "What normalization does Nemotron 3 Super switch to in Stage 2 of supervised fine-tuning, and why?" \
  --base-url http://127.0.0.1:8080/v1 \
  --model "YOUR_MODEL_ID"
```

The CLI runs hybrid retrieval and MiniLM reranking, then sends the top three passages to the model. It prints the answer, resolves cited passage IDs to a paper ID and 1-based PDF page, and flags citations that refer to IDs outside the supplied passages.

- **Grounded answer.** The `dev-10` smoke test explained that Stage 2 normalizes each conversation by its own output-token count, reducing the influence of long outputs. For this query, `P1` maps to Nemotron 3 Super PDF page 19 and `P2` maps to page 18.
- **Abstention.** With “What was the training cost of GPT-4 in USD?” as the question, the CLI retrieved fresh passages. The model said those passages lacked the information needed to answer and gave no dollar estimate. Its citations described what the retrieved passages covered.

## Project layout

```text
src/researchrag/ingest.py                 # PDF extraction, chunking, and index updates
src/researchrag/retrieval.py              # Shared search, reranking, and collection validation
src/researchrag/answering.py              # Prompt construction and citation validation
src/researchrag/cli.py                    # Ingest, search, answer, and evaluate commands
src/researchrag/evaluation.py             # Shared retrieval benchmark runner
experiment/01_dense-baseline experiment.ipynb
experiment/02_overlap+hybrid search experiment.ipynb
experiment/03_recursive_chuking.ipynb       # Markdown chunking comparison
experiment/04_call_LLM.ipynb                # Grounded answers, page citations, and abstention
experiment/build_indexes.py                # Standalone Chroma and BM25 index builder
experiment/run_benchmark.py               # Standalone retrieval benchmark
experiment/config.py                      # Model IDs and benchmark cutoffs
experiment/test_benchmark.py              # Development and held-out questions and evidence spans
tests/test_answering.py                  # Offline grounded-answer test
data/                                   # Local PDFs and Chroma and BM25 indexes (ignored)
```

## Next steps

- Expand offline test coverage for ingestion and retrieval.
- Validate that Chroma and BM25 use the same corpus snapshot before retrieval.
- Expand the held-out set and report Recall@5 and p50/p95 retrieval latency across retrieval methods.
- Add optional Hermes integration using the shared retrieval pipeline.
