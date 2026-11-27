from pathlib import Path
import os,sys,subprocess,time,json,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'simulation'))
from run import OUT,MODELS,LAYOUTS,summarize
from models.spatial_sundial import ensure_architecture

def main():
 p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=2);args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 pending=[(l,'features') for l in LAYOUTS]+[(l,n) for n in MODELS for l in LAYOUTS];running={};done=[];failed=[]
 while pending or running:
  while pending and len(running)<args.jobs:
   eligible=next((i for i,(l,n) in enumerate(pending) if n not in ['sundial','spatial_sundial'] or (OUT/l/'features/complete.json').exists()),None)
   if eligible is None:break
   l,n=pending.pop(eligible)
   if n=='spatial_sundial':ensure_architecture(OUT/l/n)
   completed=(OUT/l/'features/complete.json') if n=='features' else (OUT/l/n/'predictions.csv')
   if completed.exists():done.append((l,n));continue
   log=(OUT/f'{l}_{n}.log').open('a');env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
   proc=subprocess.Popen([sys.executable,str(ROOT/'simulation/run.py'),'--layout',l,'--model',n],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env);running[(l,n)]=(proc,log)
  changed=False
  for key,(proc,log) in list(running.items()):
   code=proc.poll()
   if code is not None:
    log.close();del running[key];(done if code==0 else failed).append(key);changed=True
    if code==0 and key[1]=='features':(OUT/key[0]/'features/complete.json').write_text(json.dumps({'completed':True}))
  tmp=OUT/'queue.tmp';tmp.write_text(json.dumps({'updated_unix':time.time(),'running':list(running),'completed':done,'pending':pending,'failed':failed},indent=2));tmp.replace(OUT/'queue_status.json')
  if changed:summarize()
  # Do not hang dependent jobs forever after an encoder extraction failure.
  broken={l for l,n in failed if n=='features'}
  for task in list(pending):
   if task[0] in broken and task[1] in ['sundial','spatial_sundial']:pending.remove(task);failed.append(task)
  if pending or running:time.sleep(10)
 summarize()
 if failed:raise SystemExit('Failed '+repr(failed))
if __name__=='__main__':main()
