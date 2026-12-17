import chromadb
import json
import torch
import time
from researchrag.retrieval import search_hybrid, rerank_hits, search_chroma, search_bm25
from experiment.test_benchmark import benchmark, held_out_benchmark, has_full_evidence, first_evidence_rank
from researchrag.config import EMBEDDING_MODEL, RERANKER, HYBRID_POOL_K, EVAL_K, REPEAT
from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder
from bm25s import BM25
from statistics import median, quantiles


def _load_benchmark_cases(
    path: Path, split: str, evidence_format: str
) -> tuple[list[dict], int]:
    with path.open(encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, dict) or not isinstance(dataset.get(split), list):
        raise ValueError(f"{path}: expected a list of benchmark cases for split {split!r}")

    span_key = {"plain": "evidence_spans", "markdown": "markdown_spans"}[evidence_format]
    cases = []
    seen_ids = set()
    unanswerable = 0
    for row in dataset[split]:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not isinstance(row.get("question"), str)
            or not row["question"].strip()
        ):
            raise ValueError(f"{path}: each case in {split!r} needs an ID and a nonblank question")
        case_id = row["id"]
        if case_id in seen_ids:
            raise ValueError(f"{path}: duplicate case ID {case_id!r} in {split!r}")
        seen_ids.add(case_id)
        if row.get("answerable", True) is False:
            unanswerable += 1
            continue
        if not row.get("paper_id") or not row.get(span_key) or not row.get("evidence_pages"):
            raise ValueError(f"{path}: case {case_id!r} needs a paper ID, evidence pages, and {span_key}")
        cases.append(row)
    if not cases:
        raise ValueError(f"{path}: split {split!r} has no cases with labeled evidence")
    return cases, unanswerable


def run_evaluation(split: str, latency: bool, collection_name: str, 
                   db_path: Path | str = Path(__file__).resolve().parents[1] / 'data',
                   evidence_format: str = "plain",
                   benchmark_file: Path | None = None):
    if benchmark_file is None:
        cases = benchmark if split == "dev" else held_out_benchmark
        unanswerable = 0
    else:
        cases, unanswerable = _load_benchmark_cases(benchmark_file, split, evidence_format)

    db_path = Path(db_path)
    bm25_dir = db_path / 'bm25' / f'bm25_{collection_name}'

    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    reranker = CrossEncoder(RERANKER)
    client = chromadb.PersistentClient(db_path)
    collection = client.get_collection(collection_name)
    bm25_retriever = BM25.load(bm25_dir)

    with open (bm25_dir / "chunk_ids.json") as file:
        chunk_ids = json.load(file)

    hybrid_ms = []
    rerank_ms = []
    combined_ms = []

    print(f"\n\nSplit: {split} ({len(cases)} questions)")
    if benchmark_file is not None:
        print(f"Benchmark file: {benchmark_file}")
        print(f"Unanswerable cases reserved for abstention evaluation: {unanswerable}")
    print("Embedding device:", embedding_model.device)
    print("Reranker device:", reranker.device)
    print("PyTorch threads:", torch.get_num_threads())

    if not latency: repeat = 0 
    else: repeat = REPEAT

    for i in range(repeat + 1):
        
        bm25_hits = 0
        dense_hits = 0
        hybrid_hits = 0
        reranked_hits = 0

        bm25_mrr = 0
        dense_mrr = 0
        hybrid_mrr = 0
        reranked_mrr = 0

        for case in cases:
            query = case['question']
            bm25 = search_bm25(query=query,
                            retriever=bm25_retriever,
                            chunk_ids=chunk_ids,
                            collection=collection,
                            top_k=10)
            dense = search_chroma(query=query,
                                model=embedding_model,
                                collection=collection,
                                top_k=10)
            hybrid_start_time = time.perf_counter()
            hybrid = search_hybrid(query=query,
                                model=embedding_model,
                                collection=collection,
                                bm25_retriever=bm25_retriever,
                                chunk_ids=chunk_ids,
                                candidate_k=10,
                                top_k=HYBRID_POOL_K)
            hybrid_end_time = time.perf_counter()

            rerank_start_time = time.perf_counter()
            reranked = rerank_hits(query = query,
                                hits = hybrid,
                                reranker = reranker,
                                top_k = 10)
            rerank_end_time = time.perf_counter()

            bm25_hit = has_full_evidence(bm25[:EVAL_K], case, evidence_format = evidence_format)
            dense_hit = has_full_evidence(dense[:EVAL_K], case, evidence_format = evidence_format)
            hybrid_hit = has_full_evidence(hybrid[:EVAL_K], case, evidence_format = evidence_format)
            reranked_hit = has_full_evidence(reranked[:EVAL_K], case, evidence_format = evidence_format)

            bm25_rank = first_evidence_rank(bm25, case, evidence_format = evidence_format)
            dense_rank = first_evidence_rank(dense, case, evidence_format = evidence_format)
            hybrid_rank = first_evidence_rank(hybrid, case, evidence_format = evidence_format)
            reranked_rank = first_evidence_rank(reranked, case, evidence_format = evidence_format)

            bm25_mrr += (1 / bm25_rank if bm25_rank else 0)
            dense_mrr += (1 / dense_rank if dense_rank else 0)
            hybrid_mrr += (1 / hybrid_rank if hybrid_rank else 0) 
            reranked_mrr += (1 / reranked_rank if reranked_rank else 0)
            
            bm25_hits += bm25_hit
            dense_hits += dense_hit
            hybrid_hits += hybrid_hit
            reranked_hits += reranked_hit

            hybrid_time = hybrid_end_time - hybrid_start_time
            rerank_time = rerank_end_time - rerank_start_time

            if i > 0:
                hybrid_ms.append(hybrid_time * 1000)
                rerank_ms.append(rerank_time * 1000)
                combined_ms.append((hybrid_time + rerank_time) * 1000)


            if i == 0:
                print(f'\nid: {case['id']}')
                print(f'Paper: {case['paper_id']}')
                print(f'Evidence Page: {case['evidence_pages']}')
                print(f'Question: {case['question']}\n')
                print(f'Results: bm25: {bm25_hit} | dense: {dense_hit} | hybrid: {hybrid_hit} | reranked: {reranked_hit}')
                if benchmark_file is not None:
                    print(f"First evidence rank @10: bm25: {bm25_rank} | dense: {dense_rank} | hybrid: {hybrid_rank} | reranked: {reranked_rank}")


    print(f'\n\nOverall hit@{EVAL_K}: bm25: {bm25_hits}/{len(cases)} | dense: {dense_hits}/{len(cases)} | hybrid: {hybrid_hits}/{len(cases)} | reranked: {reranked_hits}/{len(cases)}')
    print(f'MRR@10: bm25: {bm25_mrr/len(cases)} | dense: {dense_mrr/len(cases)} | hybrid: {hybrid_mrr/len(cases)} | reranked: {reranked_mrr/len(cases)}')
    if latency:
        print('\nLatency: ')
        for label, samples in ([('Hybrid', hybrid_ms),
                                ('Rerank', rerank_ms),
                                ('Combined', combined_ms)]):
            p50 = median(samples)
            p95 = quantiles(samples, n = 100, method="inclusive")[94]
            print(f"{label} (n={len(samples)}) — p50 {p50:.2f} ms, p95 {p95:.2f} ms")
