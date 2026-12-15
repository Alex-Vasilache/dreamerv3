import json,glob,os,sys,numpy as np
pat=sys.argv[1:]
def last(f,keys,n=40):
  rows=[]
  with open(f,'rb') as fh:
    fh.seek(0,2); sz=fh.tell(); fh.seek(max(0,sz-3_000_000)); data=fh.read().decode(errors='ignore').splitlines()[1:]
  rows=[json.loads(l) for l in data if l.startswith('{')]
  step=rows[-1]['step'] if rows else 0
  out={}
  for k in keys:
    v=[r[k] for r in rows if k in r][-n:]
    out[k]=np.mean(v) if v else float('nan')
  return step,out
K=['epstats/log/charges/avg','epstats/log/upright/avg','train/fear/ret','epstats/log/age_s/max','epstats/log/dist_charger/avg']
for p in pat:
  for d in sorted(glob.glob(p)):
    f=d+'/logdir/metrics.jsonl'
    if not os.path.exists(f): print(os.path.basename(d),'no metrics'); continue
    s,o=last(f,K)
    print(f"{os.path.basename(d)[:34]:34s} {s/1e6:5.2f}M charges={o[K[0]]:.2f} upright={o[K[1]]:.2f} fear={o[K[2]]:.3f} life={o[K[3]]:.0f} dch={o[K[4]]:.2f}")
