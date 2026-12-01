import pymupdf
import hashlib
from pathlib import Path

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

def chunk_pages(pages: list[dict], words_per_chunks=150, overlap_words=0) -> list[dict]:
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