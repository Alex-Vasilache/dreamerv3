import json,glob,numpy as np,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
P=['/work/DoyaU/vasilache/work/','/bucket/DoyaU/vasilache/bucket/results/dreamerv3/','/work/DoyaU/vasilache/work/affect_scratch/ias_metrics/']
def find(e):
  for p in P:
    g=glob.glob(p+e+'_*/logdir/metrics.jsonl')
    if g: return g[0]
G=[('no modulation',['e45175','e45176','e45179'],'#0072B2','o','-'),('hand-coded literature steering',['e45177','e45178','e45180'],'#D55E00','^','--'),('random modulation (same amount)',['e45181','e45182'],'#CC79A7','s',':')]
K=[('epstats/log/charges/avg','charges per life (A)'),('epstats/log/upright/avg','upright (0-1; ~0 = lying on a bumper)')]
def curve(f,k):
  s=np.array([(r['step'],r[k]) for r in map(json.loads,open(f)) if k in r])
  b=(s[:,0]//2.5e5).astype(int); u=np.unique(b)
  return (u+0.5)*0.25, np.array([s[b==i,1].mean() for i in u])
fig,axs=plt.subplots(1,2,figsize=(14,5.2))
for name,es,c,m,ls in G:
  fs=[find(e) for e in es]; fs=[f for f in fs if f]
  for ax,(k,t) in zip(axs,K):
    cs=[curve(f,k) for f in fs]; n=min(len(x) for x,_ in cs)
    Y=np.stack([y[:n] for _,y in cs]); x=cs[0][0][:n]
    ax.plot(x,Y.mean(0),color=c,marker=m,ls=ls,lw=2,ms=5,label=f'{name} (n={len(fs)})')
    ax.fill_between(x,Y.min(0),Y.max(0),color=c,alpha=0.12)
for ax,(k,t) in zip(axs,K):
  ax.set_title(t,fontsize=13); ax.set_xlabel('env steps (M)'); ax.grid(color='#ddd',lw=.7)
  for s in ('top','right'): ax.spines[s].set_visible(False)
axs[0].legend(frameon=False,fontsize=9,loc='upper left')
fig.suptitle('Step 4 (phase A, after the imagination fix): steering by the four modulators, informative or random, stops learning to feed',fontsize=12)
fig.tight_layout(); fig.savefig('/apps/unit/DoyaU/vasilache/apps/code/robot/dreamerv3/docs/figs/step4_A_1130.png',dpi=130,facecolor='white')
