from researchrag.retrieval import search_bm25, search_chroma, search_hybrid
from test_benchmark import benchmark, has_full_evidence
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL
from bm25s import BM25
from pathlib import Path
import chromadb
import json

data_dir = Path(__file__).resolve().parents[1] / 'data'
bm25_dir = data_dir / 'bm25' / 'bm25_overlap_150_30'

embedding_model = SentenceTransformer(EMBEDDING_MODEL)
client = chromadb.PersistentClient(str(data_dir))
overlap_150_30 = client.get_collection('overlap_150_30')
bm25_retriever = BM25.load(bm25_dir)

with open (f'{str(bm25_dir)}/chunk_ids.json') as f:
    chunk_ids = json.load(f)

bm25_hits = 0
dense_hits = 0
hybrid_hits = 0

for case in benchmark:
    query = case['question']
    bm25 = search_bm25(query=query,
                       retriever=bm25_retriever,
                       chunk_ids=chunk_ids,
                       collection=overlap_150_30,
                       top_k=3)
    dense = search_chroma(query=query,
                          model=embedding_model,
                          collection=overlap_150_30,
                          top_k=3)
    hybrid = search_hybrid(query=query,
                           model=embedding_model,
                           collection=overlap_150_30,
                           bm25_retriever=bm25_retriever,
                           chunk_ids=chunk_ids,
                           candidate_k=10,
                           top_k=3)
    bm25_hit = has_full_evidence(bm25, case)
    dense_hit = has_full_evidence(dense, case)
    hybrid_hit = has_full_evidence(hybrid, case)

    bm25_hits += bm25_hit
    dense_hits += dense_hit
    hybrid_hits += hybrid_hit

    print(f'\nid: {case['id']}')
    print(f'Paper: {case['paper_id']}')
    print(f'Evidence Page: {case['evidence_pages']}')
    print(f'Question: {case['question']}\n')
    print(f'Results: bm25: {bm25_hit} | dense: {dense_hit} | hybrid: {hybrid_hit}')


print(f'\n\nOverall: bm25: {bm25_hits}/{len(benchmark)} | dense: {dense_hits}/{len(benchmark)} | hybrid: {hybrid_hits}/{len(benchmark)}')