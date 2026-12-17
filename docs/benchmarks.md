# Retrieval benchmarks

| Benchmark | Corpus | Development | Held-out | How to select it |
| --- | --- | ---: | ---: | --- |
| [13-paper corpus](#13-paper-corpus) | 13 language-model and machine-learning papers | 13 scored questions | 13 scored questions | Pass `--benchmark-file data/benchmark/research-papers-v1.json` and select an index |
| [Two-paper pilot](#two-paper-pilot) | Nemotron 3 Super and Attention Is All You Need | 11 scored questions | 5 scored questions | Run `evaluate` with its defaults |

Run the commands below from the repository root. Both benchmarks compare dense search, BM25, hybrid reciprocal rank fusion (RRF), and hybrid with MiniLM reranking. Hybrid takes up to ten candidates from each retriever, fuses their rankings with RRF `k=60`, and passes up to twenty candidates to MiniLM. The embedding and reranker models and benchmark defaults live in [config.py](../src/researchrag/config.py).

- **Hits@3** counts questions for which one of the first three results contains a complete labeled evidence span.
- **MRR@10** averages the reciprocal of the first evidence rank. A hit at rank 4 contributes 0.25, and a miss in the top ten contributes zero.
- **Latency** reports the median (p50) and 95th percentile (p95) after one warm-up pass and five measured passes. Combined latency sums retrieval and reranking for each query before computing percentiles. The command prints model devices and the PyTorch thread count. Retrieval evaluation runs without a generation server or API credentials.

## 13-paper corpus

The local benchmark file `data/benchmark/research-papers-v1.json` currently contains **v1.2**. It records the 13 source PDFs and their SHA-256 checksums. Each paper contributes one development question and one held-out question, with a reference answer, 1-based PDF page, and evidence spans for both plain text and Markdown. Each split also contains one abstention case reserved for answer evaluation. The retrieval score uses the 13 answerable cases.

### Run the 13-paper benchmark

The examples use saved Chroma and BM25 indexes. To rebuild an index, ingest the 13 PDFs listed in the benchmark file using the extraction and chunking settings in the table. Keep the BM25 index and its ordered `chunk_ids.json` with the matching Chroma collection.

| Index | `--db-path` | `--collection` | `--evidence-format` | Chunks |
| --- | --- | --- | --- | ---: |
| Fixed windows | `data/indexes/research-papers-v1` | `research_papers_v1` | `plain` | 1,822 |
| Plain-text recursive | `data/indexes/research-papers-recursive-v1` | `research_papers_recursive_v1` | `plain` | 1,960 |
| Markdown recursive | `data/indexes/research-papers-markdown-recursive-v1` | `research_papers_markdown_recursive_v1` | `markdown` | 1,991 |

All three use a 150-word chunk limit and a 30-word overlap setting. The recursive indexes use the default separators, with headings available as split points.

```bash
uv run python -m researchrag.cli evaluate \
  --benchmark-file data/benchmark/research-papers-v1.json \
  --db-path data/indexes/research-papers-v1 \
  --collection research_papers_v1 \
  --evidence-format plain \
  --split dev
```

To switch indexes, change the three options together using the table. Use `--split held-out` for reporting after tuning on the development set. Add `--latency` for 65 measured samples per timing category on either split. The evaluator prints each method’s first evidence rank for every question.

### Development results

Each cell shows Hits@3 and MRR@10.

| Retrieval method | Fixed windows | Plain-text recursive | Markdown recursive |
| --- | --- | --- | --- |
| Dense | 6/13, 0.4020 | 7/13, 0.3443 | 7/13, 0.4406 |
| BM25 | 9/13, 0.4893 | 10/13, 0.5026 | 9/13, 0.4872 |
| Hybrid | 5/13, 0.4907 | 6/13, 0.4573 | 7/13, 0.5612 |
| Hybrid + MiniLM | 11/13, 0.6026 | 11/13, 0.4487 | 9/13, 0.6424 |

The local report `data/benchmark/research-papers-v1.2-markdown-dev.txt` contains both recursive commands and their per-question ranks.

### Held-out results

Each cell shows Hits@3 and MRR@10.

| Retrieval method | Fixed windows | Plain-text recursive | Markdown recursive |
| --- | --- | --- | --- |
| Dense | 9/13, 0.5538 | 9/13, 0.5256 | 8/13, 0.5077 |
| BM25 | 9/13, 0.6846 | 8/13, 0.5662 | 9/13, 0.6538 |
| Hybrid | 10/13, 0.6585 | 8/13, 0.5514 | 9/13, 0.6610 |
| Hybrid + MiniLM | 10/13, 0.5841 | 11/13, 0.6930 | 9/13, 0.5969 |

### Held-out latency comparison for v1.2

On December 17, 2026, the two configurations ran sequentially on ARM64 macOS with CPU inference and four PyTorch threads. Both used the same 13 papers, 13 scored questions, and plain-text evidence labels.

| Configuration | Hits@3 | MRR@10 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Fixed windows + hybrid | 10/13 | 0.6585 | 13.39 | 16.53 |
| Plain-text recursive + hybrid + MiniLM | 11/13 | 0.6930 | 296.00 | 463.91 |

Plain-text recursive chunking with MiniLM found top-three evidence for one more question and added 282.61 ms to median retrieval latency. The fixed-window row times hybrid search. The recursive row includes hybrid search and reranking.

The local report `data/benchmark/research-papers-v1.2-held-out-latency.txt` records both commands, per-question ranks, and stage timings.

#### Earlier fixed-window timing for v1.1

The December 17, 2026 run on `research_papers_v1` reported these timings for 65 samples per stage. The fixed-window quality scores are the same as the v1.2 held-out table.

| Timed stage | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| Hybrid retrieval | 9.21 | 14.01 |
| MiniLM reranking | 83.86 | 124.73 |
| Hybrid + MiniLM | 94.58 | 133.61 |

In that run on fixed windows, MiniLM kept Hits@3 at 10/13, lowered MRR@10 by 0.0745, and added 85.37 ms to median latency.

## Two-paper pilot

The built-in questions in [experiment/test_benchmark.py](../experiment/test_benchmark.py) cover Nemotron 3 Super and Attention Is All You Need. The default evaluation uses the `overlap_150_30` Chroma collection and BM25 under `data/bm25/bm25_overlap_150_30/`. These indexes contain the same 254 fixed-window chunks, with 150 words per chunk and 30 words of overlap.

### Build the two-paper index in JupyterLab

Launch JupyterLab from the experiment directory so the notebooks’ relative paths resolve correctly.

```bash
cd experiment
uv run --with jupyterlab --with ipykernel jupyter lab
```

1. Open [01_dense-baseline experiment.ipynb](<../experiment/01_dense-baseline experiment.ipynb>) and run the cells in order. It extracts and chunks both papers without overlap, stores embeddings under `data/`, and compares the first three Chroma results with exhaustive cosine search on seven development questions.
2. Open [02_overlap+hybrid search experiment.ipynb](<../experiment/02_overlap+hybrid search experiment.ipynb>) in the same session. The notebook looks up the zero-overlap collection as `normal_150`. If the baseline created `collection`, use that name in both lookup cells. Run the cells in order to create `overlap_150_30` and save its BM25 index and ordered `chunk_ids.json`.

### Run the two-paper benchmark

```bash
uv run python -m researchrag.cli evaluate --split dev
uv run python -m researchrag.cli evaluate --split held-out
```

| Retrieval method | Dev Hits@3 | Dev MRR@10 | Held-out Hits@3 | Held-out MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 8/11 | 0.7532 | 4/5 | 0.6000 |
| BM25 | 10/11 | 0.8409 | 4/5 | 0.6000 |
| Hybrid RRF | 10/11 | 0.8160 | 4/5 | 0.6000 |
| Hybrid RRF + MiniLM | 11/11 | 1.0000 | 4/5 | 0.8000 |

For `dev-10`, either PDF page 18 or 19 supplies evidence. MiniLM moved the page 19 passage from rank 7 to rank 1 and the page 18 passage from rank 12 to rank 2. Reranking preserved all ten existing hybrid hits. The earlier notebook comparison using 224 dense chunks with zero overlap scored 5/11. Five of the eleven development questions were chosen to test chunk boundaries.

On the held-out split, reranking placed the evidence first for four questions. All four methods missed `held-out-05` in the top ten. That question asks about sequence lengths and motivation in Nemotron 3 Super’s long-context training.

### Two-paper retrieval latency

The development split has 55 measured samples per stage. The held-out split has 25 per stage.

| Run | Timed stage | p50 (ms) | p95 (ms) |
| --- | --- | ---: | ---: |
| CPU, four PyTorch threads | Hybrid retrieval | 14.00 | 16.60 |
| CPU, four PyTorch threads | Reranking | 231.91 | 372.45 |
| CPU, four PyTorch threads | Hybrid + reranking | 247.55 | 386.29 |
| Local MPS run | Hybrid + reranking | 89.36 | 128.19 |

### Two-paper Markdown chunking experiments

Open [03_recursive_chuking.ipynb](../experiment/03_recursive_chuking.ipynb) in JupyterLab. Run the setup and function-definition cells, then the two cells under **Test** to build and query the five Markdown collections. The notebook reports both splits and the first complete-evidence rank in the top ten.

These runs use Markdown extracted from the same two PDFs, a 150-word limit, the same BGE embedding model, and dense cosine search. The evaluator uses `evidence_format="markdown"` to read the [Markdown evidence spans](../experiment/test_benchmark.py). Overlapping chunks repeat up to 30 words within the page or heading section when space allows.

| Recursive chunking | Overlap | Chunks | Dev Hits@3 | Dev MRR@10 | Held-out Hits@3 | Held-out MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Heading-free | 0 | 254 | 10/11 | 0.7727 | 4/5 | 0.7000 |
| Heading-free | Up to 30 | 301 | 10/11 | 0.8333 | 4/5 | 0.4333 |
| Enforced heading boundaries | 0 | 287 | 11/11 | 0.8030 | 3/5 | 0.6500 |
| Enforced heading boundaries | Up to 30 | 320 | 9/11 | 0.7630 | 4/5 | 0.6000 |
| Optional heading splits | 0 | 256 | 11/11 | 0.9091 | 4/5 | 0.7000 |

The heading-free and enforced runs share the same paragraph, sentence, and word fallback rules. Enforcing a heading boundary keeps chunks within a section. Optional heading splits add a heading rule for oversized pieces and allow adjacent pieces to merge across headings.

With zero overlap, optional headings led on development MRR@10 and tied the heading-free baseline on both held-out metrics, with two more chunks. In both tested pairs, overlap lowered held-out MRR@10. The held-out split here has five questions.

#### Earlier Markdown chunking pilot

The initial comparison used zero overlap. Evidence coverage counts questions with at least one complete-evidence chunk anywhere in the collection.

| Markdown chunking | Chunks | Dev Hits@3 | Dev MRR@10 | Held-out Hits@3 | Held-out MRR@10 | Held-out evidence coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed window | 224 | 5/11 | 0.4242 | 3/5 | 0.3333 | 3/5 |
| Sentence-recursive | 238 | 7/11 | 0.5584 | 3/5 | 0.3667 | 4/5 |
| Heading-aware | 289 | 11/11 | 0.7879 | 2/5 | 0.5000 | 5/5 |
