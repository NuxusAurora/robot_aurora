"""Continuous isolated NB-08 experiments, with disjoint screening and audit seeds."""
import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep
from uuid import uuid4

run = Path(__file__).resolve().parent
root = run.parents[3]
sys.path.insert(0, str(root))
from scripts.evaluate_motion import trial
from stop_trials import probe

def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

def main():
    state = run/'progress.json'
    initial = json.loads((run.parent/'status.json').read_text())['best_full_evaluation']['actor']
    progress = json.loads(state.read_text()) if state.exists() else dict(round=0,parent=str(root/initial),mode='training')
    while True:
        if shutil.disk_usage(root).free < 3*1024**3:
            sleep(60)
            continue
        n = progress['round'] + 1
        folder = run/f'round-{n:06d}-{uuid4().hex[:6]}'
        folder.mkdir()
        parent = Path(progress['parent'])
        path = parent
        training = progress['mode']=='training'
        if training:
            out = root/'evolution/candidates'/f'{run.name}-{folder.name}'
            subprocess.run([sys.executable,run/'train.py',parent,out,str(n+6200),str((4,8,16,24)[(n-1)%4]),str((1e-7,3e-7,8e-7)[(n-1)//4%3])],check=True)
            path = out/'actor.pt'
        with ProcessPoolExecutor(6) as pool:
            phases = (180,275,370,410,950,1210)
            stops = list(pool.map(probe,[(parent,840000+n*2+i,d) for i in range(2) for d in phases]))
            write(folder/'stops.json',stops)
            seeds = range(2100000+n*16,2100000+n*16+8)
            actors = (parent,path) if training else (path,)
            rows = list(pool.map(trial,[(a,s,'feedback-v3') for a in actors for s in seeds]))
        write(folder/'fresh-trials.json',rows)
        score = lambda rs: sum(x['passed'] for x in rs)
        result = dict(round=n,actor=str(path),parent=str(parent),fresh=score(rows[-8:]),parent_fresh=score(rows[:8]),stop_passed=sum(x['failure'] is None and all(x['final_contact'].values()) and x['final_height_m']>=.69 for x in stops),stop_trials=len(stops))
        if training:
            proc = subprocess.run([sys.executable,root/'scripts/evaluate_motion.py',path,'--protocol','feedback-v3','--workers','6'],stdout=subprocess.PIPE,text=True)
            if proc.returncode not in (0,2):
                raise RuntimeError('independent evaluation failed')
            (folder/'evaluation.log').write_text(proc.stdout)
            summary=json.loads(proc.stdout.splitlines()[-1])
            result['fixed']=summary['passed_trials']
            if summary['qualified'] and result['fresh']==8:
                progress.update(parent=str(path),mode='validation')
            elif result['fresh']>result['parent_fresh'] and result['fixed']>=18:
                progress['parent']=str(path)
        elif result['fresh']<8:
            progress['mode']='training'
        write(folder/'summary.json',result)
        progress.update(round=n,latest=str(folder),last_result=result)
        write(state,progress)
        print(json.dumps(result),flush=True)

if __name__=='__main__':
    main()
