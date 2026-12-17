from argparse import ArgumentParser
from researchrag.evaluation import run_evaluation
from pathlib import Path


parser = ArgumentParser(description="Run the ResearchRAG retrieval benchmark.")
parser.add_argument("--split", choices=("dev", "held-out"), default="dev")
parser.add_argument("--latency", action="store_true")
parser.add_argument("--db-path", default = Path(__file__).resolve().parents[1] / 'data')
parser.add_argument("--collection", default = "overlap_150_30")
parser.add_argument("--evidence-format", choices = ["plain", "markdown"], default = "plain")
parser.add_argument("--benchmark-file", type=Path, help="JSON file with dev and held-out question lists")
args = parser.parse_args()

run_evaluation(split = args.split, latency = args.latency,
               collection_name = args.collection,
               db_path = args.db_path, evidence_format = args.evidence_format,
               benchmark_file=args.benchmark_file)
