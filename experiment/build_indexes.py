from researchrag.ingest import extract_pages, chunk_pages, upsert_paper
from pathlib import Path
from argparse import ArgumentParser
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

parser = ArgumentParser("Add files/papers to chroma collection")
parser.add_argument("--file-path", required = True)
parser.add_argument("--db-path", default = Path(__file__).resolve().parents[1] / 'data')
parser.add_argument("--chunk", default = 150, type = int)
parser.add_argument("--overlap", default = 0, type = int)
parser.add_argument("--collection", required = True)
parser.add_argument("--version", default = "1")
args = parser.parse_args()

file_path = Path(args.file_path)
chunk_size = args.chunk
overlap = args.overlap
database_dir = args.db_path
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

client = PersistentClient(database_dir)
collection = client.get_or_create_collection(args.collection, metadata={
                                                     'hnsw:space': 'cosine',
                                                     'embedding_model': EMBEDDING_MODEL,
                                                     'words_per_chunk': chunk_size,
                                                     'overlap_words': overlap,
                                                     'pipeline_version': args.version
                                                 })

pages = extract_pages(path = file_path)
chunks = chunk_pages(pages, words_per_chunks = chunk_size, overlap_words = overlap)
embeddings = embedding_model.encode([chunk['text'] for chunk in chunks])


upsert_paper(collection = collection, paper_id = file_path.stem, chunks = chunks,
             embeddings = embeddings, expected_metadata = {
                                                                "embedding_model": EMBEDDING_MODEL,
                                                                "words_per_chunk": chunk_size,
                                                                "overlap_words": overlap,
                                                                "pipeline_version": args.version,
                                                            })
