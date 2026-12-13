import re
from bm25s import BM25
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
from chromadb.api.models.Collection import Collection

def validate_collection(collection: Collection, expected_metadata: dict) -> None:
    metadata = collection.metadata or {}
  
    for field in expected_metadata:
        if metadata.get(field, "<missing>") != expected_metadata[field]:
            raise ValueError(
                            f"{field}: expected {expected_metadata[field]!r}, "
                            f"stored {metadata.get(field, '<missing>')!r}"
                        )

# dense search

def search_chroma(query: str, model: SentenceTransformer, collection: Collection, top_k: int = 3, query_prefix: str = 'Represent this sentence for searching relevant passages: '):
    if len(query.strip()) < 1:
            raise ValueError("Query must not be blank")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    
    q_embeddings = model.encode([query_prefix
                                + query])
    hits = collection.query(
            query_embeddings=q_embeddings,
            n_results=top_k)
    return [{"rank": i + 1,
                "chunk_id": hits['ids'][0][i],
                "score": float(1 - hits['distances'][0][i]),
                "text": hits['documents'][0][i],
                "metadata": {
                    "paper_id": hits['metadatas'][0][i]['paper_id'],
                    "source_sha256": hits['metadatas'][0][i]['source_sha256'],
                    "page": hits['metadatas'][0][i]['page'],
                    "start_word": hits['metadatas'][0][i]['start_word'],
                    "end_word": hits['metadatas'][0][i]['end_word']
                }} 
            for i in range(len(hits["ids"][0]))]

# bm25 search

def tokenize(text:str):
    text = text.lower()
    return re.findall(r"\w+", text)

def search_bm25(query: str, retriever: BM25, chunk_ids: list, collection: Collection, top_k: int = 3):
    if len(query.strip()) < 1:
        raise ValueError("Query must not be blank")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    
    results = retriever.retrieve([tokenize(query)], k = top_k)
    ranked_ids = [(chunk_ids[idx], score) for idx, score in zip(results.documents[0], results.scores[0]) if score > 0]

    if ranked_ids:
        fetched = collection.get(ids=[chunk_id for chunk_id, _ in ranked_ids], include=['documents', 'metadatas'])

        chunks_by_ids = {chunk_id: {'text': text, 'metadata': metadata} 
                                    for chunk_id, text, metadata in 
                                    zip(fetched['ids'], fetched['documents'], fetched['metadatas'])}
    else:
        chunks_by_ids = {}

    return [{'rank': rank, 
             'chunk_id': chunk_id, 
             'score': float(score),
             **chunks_by_ids[chunk_id]} for rank, (chunk_id, score) in enumerate(ranked_ids, start=1)]



# hybrid search
def rrf(rankings: list, k: int = 60) -> list:
    hybrid_scores = {}
    for ranking in rankings:
        seen = set()

        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id not in hybrid_scores:
                hybrid_scores[chunk_id] = 1/(k+rank)
                seen.add(chunk_id)
            else:
                if chunk_id not in seen:
                    hybrid_scores[chunk_id] += 1/(k+rank)
                    seen.add(chunk_id)
    hybrid_score_list = [(chunk_id, hybrid_scores[chunk_id]) for chunk_id in hybrid_scores]
    return sorted(hybrid_score_list, key= lambda chunk: (-chunk[1], chunk[0]))

def search_hybrid(query: str, model: SentenceTransformer, collection: Collection, bm25_retriever: BM25, chunk_ids: list, candidate_k: int = 10, top_k: int = 3):
    if len(query.strip()) < 1:
        raise ValueError("Query must not be blank")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    dense_hits = search_chroma(query, model=model, collection=collection, top_k=candidate_k)
    bm_25_hits = search_bm25(query=query, retriever=bm25_retriever, chunk_ids=chunk_ids, collection=collection, top_k=candidate_k)
    dense_id = [chunk['chunk_id'] for chunk in dense_hits]
    bm_25_id = [chunk['chunk_id'] for chunk in bm_25_hits]

    ranked_ids = rrf([dense_id, bm_25_id], k=60)
    hybrid_hits = []
    rank = 1
    for chunk_id, score in ranked_ids[:top_k]:
        seen = set()
        for chunk in dense_hits:
            if chunk_id == chunk['chunk_id']:
                hybrid_hits.append({**chunk, 
                                    "rank": rank, 
                                    "score": score})
                rank += 1
                seen.add(chunk_id)
        for chunk in bm_25_hits:
            if chunk_id == chunk['chunk_id'] and chunk_id not in seen:
                hybrid_hits.append({**chunk, 
                                    "rank": rank, 
                                    "score": score})
                rank += 1
                seen.add(chunk_id)

    return hybrid_hits

# rerank

def rerank_hits(query: str, hits: list, reranker: CrossEncoder , top_k: int = 3):
    if len(query.strip()) < 1:
        raise ValueError("Query must not be blank")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not hits:
        return []
    
    reranked_scores = reranker.predict([(query, hit['text']) for hit in hits])
    reranked = []

    for i, hit in enumerate(hits):
        reranked.append(
            {**hit,
             'score': reranked_scores[i]}
        )

    reranked = sorted(reranked, key = lambda hit: (-hit['score'], hit['chunk_id']))
    top_hits = reranked[:top_k]
    for i, hit in enumerate(top_hits):
        hit['rank'] = i + 1
    return top_hits

def display_retrieval(hits: list):

    for hit in hits:
        print(f"\n\nRank: {hit['rank']}")
        print(f"Paper Id: {hit['metadata']['paper_id']} | Page: {hit['metadata']['page']} | Chunk Id: {hit['chunk_id']}")
        print(f"\nText: {hit['text']}")