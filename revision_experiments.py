"""Post-review analyses: persistence as a candidate, tuned boosting, layout-matched and gate-first timing,
single-record latency, threshold stability, and tail error. Uses the data preparation of experiment.py unchanged."""
from revision_common import *
from threadpoolctl import threadpool_limits
threadpool_limits(1)
R={};yv,yt=ys[1],ys[2];xv,xt=xs[1],xs[2]
sv=df.loc[masks[1],'change'].fillna(np.inf).to_numpy();st=df.loc[masks[2],'change'].fillna(np.inf).to_numpy()
S=mk_ridge().fit(xs[0],ys[0]);B0=mk_boost().fit(xs[0],ys[0])
a=time.perf_counter();T1=mk_boost(loss='absolute_error',learning_rate=.05,max_leaf_nodes=15,max_iter=400).fit(xs[0],ys[0]-xs[0][:,0]);R['tuned_train_s']=time.perf_counter()-a
f={'P':lambda x:x[:,0].copy(),'R':S.predict,'B':B0.predict,'T':lambda x:T1.predict(x)+x[:,0]}
pv={k:g(xv) for k,g in f.items()};pt={k:g(xt) for k,g in f.items()}
ae=lambda y,p:np.abs(y-p)
def met(y,p):e=ae(y,p);return dict(mae=e.mean(),rmse=(e**2).mean()**.5,p95=np.quantile(e,.95))
R['static']={k:dict(val=met(yv,pv[k]),test=met(yt,pt[k]),test_high=ae(yt,pt[k])[yt>=150].mean()) for k in f}
th=np.unique(np.r_[-np.inf,0,np.quantile(sv[np.isfinite(sv)],np.linspace(0,1,101)),np.inf])
days=df.loc[masks[2],'date'].dt.floor('D').to_numpy();u,inv=np.unique(days,return_inverse=True);cnt=np.bincount(inv)
def boot(d):
    w=np.bincount(inv,d);g=np.random.default_rng(2026);i=g.integers(0,len(u),(2000,len(u)));return np.quantile(w[i].sum(1)/cnt[i].sum(1),[.025,.975]).tolist()
def select(l,h,eps,mask=None,met_='mae'):
    k=slice(None) if mask is None else mask
    el,eh,s=ae(yv,pv[l])[k],ae(yv,pv[h])[k],sv[k];b=eh.mean();best=None
    for t in th:
        u_=s>t;v=np.where(u_,eh,el).mean()
        if v<=b*(1+eps)+1e-12:
            c=(u_.mean(),v,t)
            if best is None or c[:2]<best[:2]:best=c
    return best
R['select']={}
for h in'BT':
  for l in'RP':
    for e in(0,.02,.05,.1):
        q,v,t=select(l,h,e);us=st>t;p=np.where(us,pt[h],pt[l])
        rnd=[ae(yt,np.where(np.random.default_rng(z).random(len(yt))<us.mean(),pt[h],pt[l])) for z in range(30)]
        R['select'][f'{l}{h}{e}']=dict(threshold=t,val_q=q,val_mae=v,test_q=us.mean(),**met(yt,p),rel=ae(yt,p).mean()/ae(yt,pt[h]).mean()-1,ci=boot(ae(yt,p)-ae(yt,pt[h])),rnd_mae=np.mean([r.mean() for r in rnd]),rnd_sd=np.std([r.mean() for r in rnd],ddof=1),rnd_rmse=np.mean([(r**2).mean()**.5 for r in rnd]))
R['ci_static']={f'{a_}-{b_}':[float((ae(yt,pt[a_])-ae(yt,pt[b_])).mean()),*boot(ae(yt,pt[a_])-ae(yt,pt[b_]))] for a_,b_ in[('P','B'),('R','P'),('B','T'),('P','T'),('R','T')]}
# threshold stability on validation
mon=df.loc[masks[1],'target_date'].dt.month.to_numpy();sta=df.loc[masks[1],'station'].to_numpy()
sea={'winter':(12,1,2),'spring':(3,4,5),'summer':(6,7,8),'autumn':(9,10,11)};R['stab']={}
for l,h in('RB','PT','PB'):
    o={}
    for n,ms in sea.items():o[n]=select(l,h,.02,np.isin(mon,ms))
    for n in np.unique(sta):o[n]=select(l,h,.02,sta==n)
    R['stab'][l+h]=o
# error by change bin (test)
R['bins']=[]
for lo,hi in((-1,1),(1,5),(5,10),(10,20),(20,50),(50,1e9)):
    k=(st>lo)&(st<=hi)&np.isfinite(st);R['bins'].append(dict(lo=lo,hi=hi,n=int(k.sum()),**{m:ae(yt,pt[m])[k].mean() for m in f}))
# ---- timing: every policy sees column-major input, order shuffled each round
F=np.asfortranarray(xt)
def sub(x,m):
    i=np.flatnonzero(m);o=np.empty((len(i),x.shape[1]),order='F')
    for j in range(x.shape[1]):np.take(x[:,j],i,out=o[:,j])
    return o
assert F.flags.f_contiguous and sub(F,st>1).flags.f_contiguous
tRB=R['select']['RB0.02']['threshold'];tPB=R['select']['PB0.02']['threshold'];tPT=R['select']['PT0.02']['threshold']
def wrap(x,s,l,h,t,ss):
    p=f[l](x);m=s>t
    if m.any():p[m]=f[h](ss(x,m))
    return p
def gate(x,s,l,h,t):
    m=s>t;p=np.empty(len(x))
    if m.any():p[m]=f[h](sub(x,m))
    n=~m
    if n.any():p[n]=f[l](sub(x,n))
    return p
pol={'persistence':lambda x,s:f['P'](x),'ridge':lambda x,s:f['R'](x),'boosting':lambda x,s:f['B'](x),'tuned':lambda x,s:f['T'](x),
'RB_original_rowmajor_subset':lambda x,s:wrap(x,s,'R','B',tRB,lambda x,m:x[m]),'RB_wrapper':lambda x,s:wrap(x,s,'R','B',tRB,sub),'RB_gate_first':lambda x,s:gate(x,s,'R','B',tRB),
'PB_wrapper':lambda x,s:wrap(x,s,'P','B',tPB,sub),'RT_gate_first':lambda x,s:gate(x,s,'R','T',R['select']['RT0.05']['threshold']),'PT5_wrapper':lambda x,s:wrap(x,s,'P','T',R['select']['PT0.05']['threshold'],sub),'PT_wrapper':lambda x,s:wrap(x,s,'P','T',tPT,sub)}
assert np.allclose(pol['RB_gate_first'](F,st),np.where(st>tRB,pt['B'],pt['R']));assert np.allclose(pol['RB_wrapper'](F,st),pol['RB_original_rowmajor_subset'](F,st))
g=np.random.default_rng(0);tm={k:[] for k in pol};[p(F,st) for p in pol.values()]
for _ in range(41):
    for k in g.permutation(list(pol)):
        a=time.perf_counter();pol[k](F,st);tm[k].append((time.perf_counter()-a)*1e3)
q3=lambda v:np.quantile(v,[.5,.25,.75]).tolist()
R['batch']={k:q3(v) for k,v in tm.items()}
bb=np.array(tm['boosting']);R['paired_ratio']={k:q3(np.array(v)/bb) for k,v in tm.items()}
idx=g.choice(len(F),2000,replace=False);sg={k:[] for k in pol if k!='RB_original_rowmajor_subset'}
for i in idx:
    x=np.array(F[i:i+1]);s=st[i:i+1]
    for k in g.permutation(list(sg)):
        a=time.perf_counter();pol[k](x,s);sg[k].append((time.perf_counter()-a)*1e3)
R['single']={k:q3(v)+[float(np.mean(v)),float(np.quantile(v,.95))] for k,v in sg.items()}
R['env']=dict(py=platform.python_version(),cpu=open('/proc/cpuinfo').read().split('model name\t: ')[1].split('\n')[0],pickle={k:len(pickle.dumps(m)) for k,m in(('B',B0),('T',T1))})
json.dump(R,open(out/'revision.json','w'),indent=1,default=float)
print(json.dumps(R,default=lambda v:round(float(v),4)))
