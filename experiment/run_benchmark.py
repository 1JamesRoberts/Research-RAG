from researchrag.retrieval import search_bm25, search_chroma, search_hybrid, rerank_hits
from test_benchmark import benchmark, held_out_benchmark, has_full_evidence, first_evidence_rank
from sentence_transformers import SentenceTransformer, CrossEncoder
from config import EMBEDDING_MODEL, RERANKER, EVAL_K, HYBRID_POOL_K, REPEAT
from bm25s import BM25
from argparse import ArgumentParser
from pathlib import Path
import chromadb
import json
import time
from statistics import median, quantiles
import torch


parser = ArgumentParser(description="Run the ResearchRAG retrieval benchmark.")
parser.add_argument("--split", choices=("dev", "held-out"), default="dev")
parser.add_argument("--latency", action="store_true")
args = parser.parse_args()
cases = benchmark if args.split == "dev" else held_out_benchmark

data_dir = Path(__file__).resolve().parents[1] / 'data'
bm25_dir = data_dir / 'bm25' / 'bm25_overlap_150_30'

embedding_model = SentenceTransformer(EMBEDDING_MODEL)
reranker = CrossEncoder(RERANKER)
client = chromadb.PersistentClient(str(data_dir))
overlap_150_30 = client.get_collection('overlap_150_30')
bm25_retriever = BM25.load(bm25_dir)

with open (f'{str(bm25_dir)}/chunk_ids.json') as f:
    chunk_ids = json.load(f)


hybrid_ms = []
rerank_ms = []
combined_ms = []

print(f"Split: {args.split} ({len(cases)} questions)")
print("Embedding device:", embedding_model.device)
print("Reranker device:", reranker.device)
print("PyTorch threads:", torch.get_num_threads())

if not args.latency: REPEAT = 0

for i in range(REPEAT + 1):
    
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
                        collection=overlap_150_30,
                        top_k=10)
        dense = search_chroma(query=query,
                            model=embedding_model,
                            collection=overlap_150_30,
                            top_k=10)
        hybrid_start_time = time.perf_counter()
        hybrid = search_hybrid(query=query,
                            model=embedding_model,
                            collection=overlap_150_30,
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

        bm25_hit = has_full_evidence(bm25[:EVAL_K], case)
        dense_hit = has_full_evidence(dense[:EVAL_K], case)
        hybrid_hit = has_full_evidence(hybrid[:EVAL_K], case)
        reranked_hit = has_full_evidence(reranked[:EVAL_K], case)

        bm25_rank = first_evidence_rank(bm25, case)
        dense_rank = first_evidence_rank(dense, case)
        hybrid_rank = first_evidence_rank(hybrid, case)
        reranked_rank = first_evidence_rank(reranked, case)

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
        # print(f'Latency: hybrid: {hybrid_time}s | rerank: {rerank_time}s | Total: {hybrid_time + rerank_time}s')


print(f'\n\nOverall hit@{EVAL_K}: bm25: {bm25_hits}/{len(cases)} | dense: {dense_hits}/{len(cases)} | hybrid: {hybrid_hits}/{len(cases)} | reranked: {reranked_hits}/{len(cases)}')
print(f'MRR@10: bm25: {bm25_mrr/len(cases)} | dense: {dense_mrr/len(cases)} | hybrid: {hybrid_mrr/len(cases)} | reranked: {reranked_mrr/len(cases)}')
if args.latency:
    print('\nLatency: ')
    for label, samples in ([('Hybrid', hybrid_ms),
                            ('Rerank', rerank_ms),
                            ('Combined', combined_ms)]):
        p50 = median(samples)
        p95 = quantiles(samples, n = 100, method="inclusive")[94]
        print(f"{label} (n={len(samples)}) — p50 {p50:.2f} ms, p95 {p95:.2f} ms")

