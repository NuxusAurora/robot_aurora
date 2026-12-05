"""Isolated neural-weight interpolation followed by diagnostic physics probes."""
import argparse,json,hashlib,sys,multiprocessing
from pathlib import Path
from uuid import uuid4
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
if __package__ in (None,''):sys.path.insert(0,str(ROOT))
import torch
from core.locomotion.phase_policy import PhaseActor,SCHEMA
from scripts.evaluate_motion import trial

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('left',type=Path);p.add_argument('right',type=Path);a=p.parse_args()
 torch.set_num_threads(1)
 root=ROOT/'evolution/candidates'/('motion-recombination-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+uuid4().hex[:8]);root.mkdir()
 left,right=PhaseActor.load(a.left).state_dict(),PhaseActor.load(a.right).state_dict();paths=[]
 for index,fraction in enumerate((.25,.5,.75)):
  actor=PhaseActor();actor.load_state_dict({k:(1-fraction)*left[k]+fraction*right[k] for k in left})
  folder=root/f'candidate-{index}';folder.mkdir();path=folder/'actor.pt';actor.save(path);paths.append(path)
  manifest={'schema':SCHEMA,'algorithm':'neural weight interpolation','fraction':fraction,'qualified':False,
            'parents':[hashlib.sha256(path.read_bytes()).hexdigest() for path in (a.left,a.right)],
            'actor_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
  (folder/'mutation.json').write_text(json.dumps(manifest,indent=2)+'\n')
 seeds=(500000,500001,500003,500004,500009,500010,500013,500014,500015,500019)
 with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
  rows=list(pool.map(trial,[(path,seed,'feedback-v3') for path in paths for seed in seeds]))
 ranking=[]
 for i,path in enumerate(paths):
  tests=rows[i*len(seeds):(i+1)*len(seeds)]
  (path.parent/'diagnostic.json').write_text(json.dumps({'qualified':False,'trials':tests},indent=2)+'\n')
  ranking.append({'actor':str(path),'passed_diagnostic_trials':sum(t['passed'] for t in tests)})
 (root/'ranking.json').write_text(json.dumps(ranking,indent=2)+'\n');print(root);print(json.dumps(ranking))
if __name__=='__main__':main()
