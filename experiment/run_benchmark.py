from argparse import ArgumentParser
from researchrag.evaluation import run_evaluation


parser = ArgumentParser(description="Run the ResearchRAG retrieval benchmark.")
parser.add_argument("--split", choices=("dev", "held-out"), default="dev")
parser.add_argument("--latency", action="store_true")
args = parser.parse_args()

run_evaluation(split = args.split, latency = args.latency)