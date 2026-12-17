from researchrag.ingest import build_index
from pathlib import Path
from argparse import ArgumentParser
from researchrag.config import EMBEDDING_MODEL



def main():
    parser = ArgumentParser("Add files/papers to chroma collection")
    parser.add_argument("--file-path", required = True)
    parser.add_argument("--db-path", default = Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument("--chunk-size", default = 150, type = int)
    parser.add_argument("--chunk-method", choices=["fix", "recursive"], default="fix")
    parser.add_argument("--overlap", default = 0, type = int)
    parser.add_argument("--collection", required = True)
    parser.add_argument("--version", default = "1")
    parser.add_argument("--text-format", choices=["plain", "markdown"], default = "plain")
    args = parser.parse_args()

    build_index(file_path = args.file_path, db_path = args.db_path,
                collection_name = args.collection, chunk_method = args.chunk_method,
                text_format = args.text_format,
                chunk_size = args.chunk_size, overlap = args.overlap,
                embedding_model = EMBEDDING_MODEL, version = args.version)


if __name__ == "__main__":
    main()