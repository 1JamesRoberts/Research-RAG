import pymupdf
import hashlib
import re
import json
from pathlib import Path
from researchrag.retrieval import validate_collection, tokenize
from researchrag.config import EMBEDDING_MODEL
from chromadb import Collection, PersistentClient
from bm25s import BM25
from sentence_transformers import SentenceTransformer
from typing import Literal

def extract_pages(path: Path) -> list[dict]:
    
    with pymupdf.open(path) as doc:
        pages = []
        id = path.stem
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        for i, page in enumerate(doc):
            pages.append({
                'paper_id': id,
                'source_sha256': sha256,
                'page': i + 1,                
                'text': page.get_text()
            })
            
        return pages

def extract_markdown_pages(pdf_path: Path) -> list[dict]:
    pages = []
    id = pdf_path.stem
    sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    with pymupdf.open(pdf_path) as doc:

        for page in range(doc.page_count):
            pages.append({
                'paper_id' : id,
                'source_sha256' : sha256,
                'page' : page + 1,
                'text' : doc.to_markdown(pages=[page], use_ocr=False)
            }
                )
    return pages

# Fixed size chunking

def chunk_pages(pages: list[dict], words_per_chunks=150, overlap_words=0) -> list[dict]:
    """Chunk pdf page with fixed chunk size"""
    if words_per_chunks <= 0:
        raise ValueError("Chunk size must be positive")
    if not 0 <= overlap_words < words_per_chunks:
        raise ValueError("Overlap must satisfy 0 <= overlap < chunk size")
    chunks = []
    for page in pages:
        words = page['text'].split()
        stride = words_per_chunks - overlap_words
        for i in range(0, len(words), stride):
            chunks.append({
                'paper_id': page['paper_id'],
                'source_sha256': page['source_sha256'],
                'page': page['page'], 
                'start_word': i,
                'end_word': min(i + words_per_chunks, len(words)),
                'chunk_id' : (
                    f"{page['paper_id']}:{page['source_sha256']}:"
                    f"p{page['page']}:w{i}-{min(i + words_per_chunks, len(words))}"
                    ),
                'text': " ".join(words[i:i+words_per_chunks])
            })
            if i + words_per_chunks >= len(words):
                break
            
    return chunks


# Recursive chunking
def recursive_chunk_pages(pages: list[dict], 
                          separators: list[str] = [r"(?m)(?=^#{1,6}[ \t])", r"\n[ \t]*\n+", r"(?<=[.!?])\s+", " "],
                          boundary_separator: str  = None,
                          words_per_chunks: int = 150,
                          overlap_words: int = 0) -> list[dict]:
    chunks = []

    for page in pages:
        info = {
        'paper_id': page['paper_id'],
        'source_sha256': page['source_sha256'],
        'page': page['page'], 
        }
        
        if boundary_separator:
            sections = re.split(boundary_separator, page['text'])
        else: sections = [page['text']]
        start_word = 0
        for section in sections:
            pieces = split_piece(section, separators = separators, words_per_chunks = words_per_chunks)

            idx = 0
            
            while idx < len(pieces):
                words = pieces[idx].split()
                if len(words) < words_per_chunks:
                    if idx != 0 and len(words) <= words_per_chunks:
                        allowed_overlap = min(len(tail), words_per_chunks - len(words))
                        words = tail[-allowed_overlap:] + words
                        start_word -= allowed_overlap
                    while idx < len(pieces) - 1 and len(words + pieces[idx + 1].split()) <= words_per_chunks:
                        words += pieces[idx + 1].split()
                        idx += 1
                chunks.append({
                    **info,
                    'start_word': start_word,
                    'end_word': start_word + len(words),
                    'chunk_id' : (
                        f"{page['paper_id']}:{page['source_sha256']}:"
                        f"p{page['page']}:w{start_word}-{start_word + len(words)}"
                        ),
                    'text' : " ".join(words)})
                idx += 1
                start_word += len(words)
                if overlap_words != 0:
                    tail = words[-overlap_words:]
                else:
                    tail = []
    return chunks
        
        

def split_piece(text: str, separators: list[str], *, words_per_chunks: int):
    
    words = text.split()

    if not words:
        return []
    
    if len(words) <= words_per_chunks:
        return [text.strip()]
    
    if not separators:
        return [" ".join(words[pos: min(pos + words_per_chunks, len(words))]) 
                for pos in range(0, len(words), words_per_chunks)]
        
    sections = re.split(separators[0], text)

    if len(separators) > 1:
        separators = separators[1:]
    else:
        separators = []

    pieces = []
    for section in sections:
        pieces += split_piece(section.strip(), separators, words_per_chunks=words_per_chunks)
    
    return pieces

def upsert_paper(collection: Collection, paper_id: str, chunks: list, embeddings, expected_metadata: dict) -> None:
    validate_collection(collection = collection, expected_metadata = expected_metadata)
    if chunks == []:
        raise ValueError("chunks must have at least 1 element")
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length")
    for chunk in chunks:
        if paper_id != chunk["paper_id"]:
            raise ValueError("Chunk's paper_id does not match the given paper_id")

    old_ids = set(collection.get(where={"paper_id": paper_id})["ids"])
    new_ids = set()
    for i, chunk in enumerate(chunks):
        collection.upsert(
            ids=chunk["chunk_id"],
            embeddings=embeddings[i],
            documents=chunk["text"],
            metadatas={
                "paper_id": chunk["paper_id"],
                "source_sha256": chunk["source_sha256"],
                "page": chunk["page"],
                "start_word": chunk["start_word"],
                "end_word": chunk["end_word"],
            },
        )
        new_ids.add(chunk["chunk_id"])

    stale_ids = old_ids - new_ids
    for chunk_id in stale_ids:
        collection.delete(ids=chunk_id)

def rebuild_bm25_index(collection: Collection, output_dir: Path):
    bm25 = BM25(method='lucene')
    tokenized_list = []
    chunk_id_list = []
    chunks = collection.get()
    ids = chunks['ids']
    docs = chunks['documents']

    for id, doc in zip(ids, docs):
        chunk_id_list.append(id)
        tokenized_list.append(tokenize(doc))
        
    bm25.index(tokenized_list)
    bm25.save(output_dir)
    with open(f"{output_dir}/chunk_ids.json", "w", encoding="utf-8") as file:
        json.dump(chunk_id_list, file)

def build_index(file_path: str, db_path: str, collection_name: str, 
                chunk_method: Literal["fix", "recursive"], text_format: Literal["plain", "markdown"] | None = None,
                chunk_size: int = 150, overlap: int = 0, embedding_model: SentenceTransformer = EMBEDDING_MODEL, 
                version: str = "1"):
    
    file_path = Path(file_path)
    database_dir = Path(db_path)
    bm25_path=  database_dir / 'bm25' / f'bm25_{collection_name}'
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    client = PersistentClient(database_dir)
    collection = client.get_or_create_collection(collection_name, metadata={
                                                        'hnsw:space': 'cosine',
                                                        'embedding_model': EMBEDDING_MODEL,
                                                        'words_per_chunk': chunk_size,
                                                        'overlap_words': overlap,
                                                        'pipeline_version': version
                                                    })
    if not text_format:
        if chunk_method == 'fix': text_format = 'plain'
        else: text_format = 'markdown'
    elif text_format == 'plain': pages = extract_pages(path = file_path)
    elif text_format == 'markdown': pages = extract_markdown_pages(pdf_path = file_path)
    if chunk_method == 'fix':
        chunks = chunk_pages(pages, words_per_chunks = chunk_size, overlap_words = overlap)
    else:
        chunks = recursive_chunk_pages(pages, words_per_chunks = chunk_size, overlap_words = overlap)

    embeddings = embedding_model.encode([chunk['text'] for chunk in chunks])


    upsert_paper(collection = collection, paper_id = file_path.stem, chunks = chunks,
                embeddings = embeddings, expected_metadata = {
                                                            "embedding_model": EMBEDDING_MODEL,
                                                            "words_per_chunk": chunk_size,
                                                            "overlap_words": overlap,
                                                            "pipeline_version": version,
                                                            })


    rebuild_bm25_index(collection = collection, output_dir = bm25_path)

    print(f"{file_path.stem} has been added to chroma ({collection_name}) and bm25 (bm25_{collection_name})")