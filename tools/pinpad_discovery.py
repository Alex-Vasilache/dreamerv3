"""Pin pad six: discovery vs keeping. Per run (truncated at 4M): first rewarded episode,
number of rewarded episodes, solved (sustained-50 crossing), and the success rate after discovery."""
import glob,json,os,re,pickle,numpy as np
R=['/bucket/DoyaU/vasilache/bucket/results/dreamerv3','/work/DoyaU/vasilache/work']
H=4e6
rows=[]; seen=set()
for r in R:
  for d in sorted(glob.glob(f'{r}/[eh][0-9]*_pinpad_six_*pubmatch*')):
    b=os.path.basename(d)
    if b in seen or not os.path.exists(f'{d}/logdir/scores.jsonl'): continue
    seen.add(b); a=[]
    for l in open(f'{d}/logdir/scores.jsonl'):
      if 'episode/score' not in l: continue
      try: x=json.loads(l)
      except: continue
      a.append((x['step'],x['episode/score']))
    a=np.array(a)
    if not len(a) or a[:,0].max()<0.98*H: continue
    a=a[a[:,0]<H]
    cfg=re.sub(r'^[eh]\d+_pinpad_six_','',b); cfg=re.sub(r'_s\d+_j.*','',cfg); sm=re.search(r'_s(\d+)_',b); seed=sm.group(1) if sm else '?'
    hit=a[a[:,1]>0]; first=hit[0,0] if len(hit) else None
    bins=(a[:,0]//1e5).astype(int); m=np.array([a[bins==i,1].mean() if (bins==i).any() else 0 for i in range(40)])
    cross=next((i/10 for i in range(40) if np.all(m[i:]>=50)),None)
    late=a[a[:,0]>=3.5e6,1].mean()
    after=a[a[:,0]>first] if first is not None else a[:0]
    # success rate in the 500k steps after the first success
    w=after[after[:,0]<first+5e5] if first is not None else after
    rows.append(dict(run=b[:5],cfg=cfg,seed=seed,first=first,nhit=len(hit),cross=cross,late=late,
                     rate500=float((w[:,1]>0).mean()) if len(w) else None,neps=len(a),nafter=len(after),
                     hitsteps=hit[:,0].tolist()))
pickle.dump(rows,open('/home/g/george-vasilache/tmp/claude-11568/s/424437200876/scratchpad/hrl/pp6.pkl','wb'))
print(len(rows),'runs')
