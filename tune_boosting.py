"""Select boosting settings inside 2013-2014 only: fit on 2013 targets, score on 2014 targets."""
from revision_common import *
from itertools import product
td=df.loc[masks[0],'target_date'];a=(td<pd.Timestamp('2014-01-01')).to_numpy();x,y=xs[0],ys[0]
grid=list(product(['squared_error','absolute_error'],['level','change'],[.05,.1],[15,31,63]));rows=[]
xa,ya,xb,yb=x[a],y[a],x[~a],y[~a]
for g in grid:
    loss,form,lr,lv=g;o=xa[:,0] if form=='change' else 0;ob=xb[:,0] if form=='change' else 0
    M=mk_boost(loss=loss,learning_rate=lr,max_leaf_nodes=lv,max_iter=400).fit(xa,ya-o)
    for it,p in enumerate(M.staged_predict(xb),1):
        if it in(100,150,200,300,400):rows.append(dict(loss=loss,form=form,lr=lr,leaves=lv,iters=it,inner_mae=np.abs(yb-p-ob).mean(),inner_rmse=((yb-p-ob)**2).mean()**.5))
    print(rows[-1],flush=True)
pd.DataFrame(rows).sort_values('inner_mae').to_csv(out/'tune_boosting.csv',index=False)
print('n',a.sum(),(~a).sum(),'persist',np.abs(yb-xb[:,0]).mean(),'ridge',np.abs(yb-mk_ridge().fit(xa,ya).predict(xb)).mean(),'orig',np.abs(yb-mk_boost().fit(xa,ya).predict(xb)).mean())
