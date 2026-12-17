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

For the two-paper pilot and notebook examples, place your PDFs at these paths.

```text
data/papers/nemotron3super.pdf
data/papers/attention_is_all_you_need.pdf
```

PDFs and generated indexes are local. Use papers you are permitted to access and process. The embedding and reranker models download on first use.

## Retrieval benchmarks

| Benchmark | Papers | Scored questions | How to run |
| --- | ---: | --- | --- |
| [Two-paper pilot](docs/benchmarks.md#two-paper-pilot) | 2 | 11 development, 5 held-out | Run `evaluate` with the default index and built-in questions |
| [13-paper corpus](docs/benchmarks.md#13-paper-corpus) | 13 | 13 development, 13 held-out | Pass `--benchmark-file` and select the matching index and evidence format |

The 13-paper benchmark also has one abstention case per split for answer evaluation. Both benchmarks report Hits@3 and MRR@10 across dense, BM25, hybrid, and reranked retrieval. The [benchmark guide](docs/benchmarks.md) has setup instructions, commands, and results for each index, including fixed-window and recursive chunking comparisons.

## Run the grounded-answer notebook

Open [04_call_LLM.ipynb](experiment/04_call_LLM.ipynb) from JupyterLab launched in `experiment/`. The notebook uses the plain-text `overlap_150_30` Chroma collection under `data/` and the matching BM25 index and ordered `chunk_ids.json` under `data/bm25/bm25_overlap_150_30/`. To build them, follow the [two-paper index setup](docs/benchmarks.md#build-the-two-paper-index-in-jupyterlab). The notebook should print **254** for both the Chroma chunk count and the BM25 ID count.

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

From the repository root, run `search` against the [two-paper pilot's plain-text indexes](docs/benchmarks.md#two-paper-pilot). The command returns up to three ranked excerpts with paper IDs, 1-based PDF pages, and chunk IDs. It runs without a generation server or API credentials.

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
docs/benchmarks.md                       # Benchmark setup, commands, and results
tests/test_answering.py                  # Offline grounded-answer test
data/                                   # Local PDFs and Chroma and BM25 indexes (ignored)
```

## Next steps

- Expand offline test coverage for ingestion and retrieval.
- Validate that Chroma and BM25 use the same corpus snapshot before retrieval.
- Expand the held-out set and report Recall@5 and p50/p95 retrieval latency across retrieval methods.
- Add optional Hermes integration using the shared retrieval pipeline.
