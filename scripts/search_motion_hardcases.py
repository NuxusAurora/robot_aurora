"""Small isolated Gaussian neural-weight search; diagnostic probes cannot promote models."""
import argparse,hashlib,json,sys,multiprocessing
from pathlib import Path
from datetime import datetime,timezone
from uuid import uuid4
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
if __package__ in (None,''):sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from core.locomotion.phase_policy import PhaseActor,SCHEMA
from scripts.evaluate_motion import trial

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path);parser.add_argument('--seed',type=int,default=701)
    args=parser.parse_args();torch.set_num_threads(1)
    root=ROOT/'evolution/candidates'/('neural-hardcase-search-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+uuid4().hex[:8])
    root.mkdir();rng=np.random.default_rng(args.seed)
    digest=hashlib.sha256(args.parent.read_bytes()).hexdigest()
    paths=[]
    for index,scale in enumerate(np.repeat([.001,.002,.004,.008],4)):
        actor=PhaseActor.load(args.parent)
        mutation=rng.normal(0,scale,12).astype(np.float32)
        with torch.no_grad():actor.net[-1].bias.add_(torch.tensor(mutation))
        directory=root/f'candidate-{index:02d}';directory.mkdir();path=directory/'actor.pt';actor.save(path);paths.append(path)
        manifest={'schema':SCHEMA,'algorithm':'Gaussian neural output-bias parameter mutation','parent_sha256':digest,
                  'mutation':mutation.tolist(),'seed':args.seed,'sigma':float(scale),'qualified':False,'diagnostic_seeds':[500003,500005],
                  'actor_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        (directory/'mutation.json').write_text(json.dumps(manifest,indent=2)+'\n')
    tasks=[(path,seed,'feedback-v3') for path in paths for seed in (500003,500005)]
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
        results=list(pool.map(trial,tasks))
    ranking=[]
    for index,path in enumerate(paths):
        rows=results[2*index:2*index+2]
        (path.parent/'diagnostic.json').write_text(json.dumps({'qualified':False,'diagnostic_seeds':[500003,500005],'trials':rows},indent=2)+'\n')
        ranking.append({'actor':str(path.relative_to(ROOT)),'passed_diagnostic_trials':sum(r['passed'] for r in rows),
                        'minimum_steps':min(r['steps'] for r in rows)})
    ranking.sort(key=lambda r:(r['passed_diagnostic_trials'],r['minimum_steps']),reverse=True)
    (root/'ranking.json').write_text(json.dumps(ranking,indent=2)+'\n')
    print(root);print(json.dumps(ranking[:4]),flush=True)

if __name__=='__main__':main()
