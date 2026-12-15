"""Run the project's independent trial on a specified disjoint seed block."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_motion import trial

if __name__ == "__main__":
    actor, first, count, destination, workers = sys.argv[1:]
    with ProcessPoolExecutor(max_workers=int(workers)) as pool:
        rows = list(pool.map(trial, [(Path(actor), seed, "feedback-v3")
                                     for seed in range(int(first), int(first) + int(count))]))
    with Path(destination).open("x") as output:
        json.dump(rows, output, indent=2)
    print(Path(actor).parent.name, sum(row["passed"] for row in rows), "/", len(rows), flush=True)
