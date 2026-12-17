import argparse
import chromadb
import json
from researchrag.retrieval import search_hybrid, rerank_hits, display_retrieval, search_chroma, search_bm25
from researchrag.config import EMBEDDING_MODEL, RERANKER
from researchrag.answering import build_passages, get_answer, display_citations
from researchrag.ingest import build_index
from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder
from bm25s import BM25
from openai import OpenAI



parser = argparse.ArgumentParser()

sub_parsers = parser.add_subparsers(dest = "command", required = True)

answer_parser = sub_parsers.add_parser("answer")
answer_parser.add_argument("-q", "--question", required = True, help = "A question to ask")
answer_parser.add_argument("--base-url", default = "http://100.66.199.48:8080/v1")
answer_parser.add_argument("--model", default = "qwen4-35b-a3b-q4-k-m")
answer_parser.add_argument("--db-path", default = Path(__file__).resolve().parents[2] / 'data')
answer_parser.add_argument("--collection", default = "overlap_150_30")

search_parser = sub_parsers.add_parser("search")
search_parser.add_argument("-q", "--question", required = True, help = "A question to search")
search_parser.add_argument("-m", "--mode", choices = ["dense", "bm25", "hybrid", "reranked"], default = "reranked")
search_parser.add_argument("--db-path", default = Path(__file__).resolve().parents[2] / 'data')
search_parser.add_argument("--collection", default = "overlap_150_30")

eval_parser = sub_parsers.add_parser("evaluate")
eval_parser.add_argument("--split", choices=("dev", "held-out"), default="dev")
eval_parser.add_argument("--latency", action="store_true")
eval_parser.add_argument("--db-path", default = Path(__file__).resolve().parents[2] / 'data')
eval_parser.add_argument("--collection", default = "overlap_150_30")
eval_parser.add_argument("--evidence-format", choices = ["plain", "markdown"], default = "plain")
eval_parser.add_argument("--benchmark-file", type=Path, help="JSON file with dev and held-out question lists")

ingest_parser = sub_parsers.add_parser("ingest")
ingest_parser.add_argument("--file-path", required = True)
ingest_parser.add_argument("--db-path", default = Path(__file__).resolve().parents[2] / 'data')
ingest_parser.add_argument("--chunk-size", default = 150, type = int)
ingest_parser.add_argument("--chunk-method", choices=["fix", "recursive"], default="fix")
ingest_parser.add_argument("--overlap", default = 0, type = int)
ingest_parser.add_argument("--collection", required = True)
ingest_parser.add_argument("--version", default = "1")
ingest_parser.add_argument("--text-format", choices=["plain", "markdown"])

def main():
    args = parser.parse_args()

    if args.command == "ingest":
        if args.text_format:
            text_format = args.text_format
        else:
            if args.chunk_method == "fix": text_format = "plain"
            else: text_format = "markdown"
        build_index(file_path = args.file_path, db_path = args.db_path,
        collection_name = args.collection, chunk_method = args.chunk_method,
        text_format = text_format, chunk_size = args.chunk_size, 
        overlap = args.overlap, embedding_model = EMBEDDING_MODEL, version = args.version)
        return

    if args.command == "evaluate":
        from researchrag.evaluation import run_evaluation
        run_evaluation(split = args.split, latency = args.latency, 
                       collection_name = args.collection, db_path = args.db_path,
                       evidence_format = args.evidence_format, benchmark_file=args.benchmark_file)
        return
            

    question = args.question
    db_path = Path(args.db_path)
    collection_name =args.collection

    chroma_client = chromadb.PersistentClient(db_path)
    collection = chroma_client.get_collection(collection_name)

    if args.command == "search" and args.mode == "dense":
        embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        dense_hits = search_chroma(query = question, model = embedding_model, 
                             collection = collection, top_k = 3)
        display_retrieval(dense_hits)
        return

    bm25_path = db_path/"bm25"/f"bm25_{collection_name}"
    bm25_retriever = BM25.load(bm25_path)
    with open(bm25_path/"chunk_ids.json") as file:
        chunk_ids = json.load(file)

    if args.command == "search" and args.mode == "bm25":
        bm25_hits = search_bm25(query = question, retriever = bm25_retriever,
                           chunk_ids = chunk_ids, collection = collection, top_k = 3)
        display_retrieval(bm25_hits)
        return

    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    if args.command == "search" and args.mode == "hybrid":
        hybrid_hits = search_hybrid(query = question, 
                            model = embedding_model,
                            collection = collection,
                            bm25_retriever = bm25_retriever,
                            chunk_ids = chunk_ids,
                            candidate_k = 10,
                            top_k = 3)
        display_retrieval(hybrid_hits)
        return
    
    if args.command == "answer" or args.mode == "reranked":
        reranker = CrossEncoder(RERANKER)
        hybrid_hits = search_hybrid(query = question, 
                                        model = embedding_model,
                                        collection = collection,
                                        bm25_retriever = bm25_retriever,
                                        chunk_ids = chunk_ids,
                                        candidate_k = 10,
                                        top_k = 20)
    
        reranked_hits = rerank_hits(query = question,
                                    hits = hybrid_hits,
                                    reranker = reranker,
                                    top_k = 3)

    if args.command == "search":
        display_retrieval(reranked_hits)
        return



    passages = build_passages(reranked_hits)

    openai_client = OpenAI(base_url = args.base_url, api_key = "not-needed")

    def ask_llm(prompt: str) -> str:
        response = openai_client.chat.completions.create(
            model = args.model,
            messages = [{"role": "user", "content": prompt}],
            reasoning_effort='low',
            temperature = 0.6
        )
        return response.choices[0].message.content

    answer, citations = get_answer(question = question, 
                        passages = passages,
                        ask_llm = ask_llm)
    
    print(f"\n Answer: {answer}")
    display_citations(citations = citations)


    
if __name__ == "__main__":
    main()
