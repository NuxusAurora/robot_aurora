from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
run = Path(__file__).resolve().parent
root = run.parents[3]
sys.path.insert(0,str(root))
from scripts.evaluate_motion import trial
if __name__ == '__main__':
    actor = root / 'evolution/candidates' / run.name / 'actor.pt'
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(trial, [(actor, 731000+i, 'feedback-v3') for i in range(4)]))
    (run/'holdout.json').write_text(json.dumps(rows,indent=2))
