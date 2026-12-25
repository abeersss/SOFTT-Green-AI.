"""Shared setup for the revision analyses: reuses the data preparation of experiment.py unchanged."""
import os
from pathlib import Path as _Path
HERE=_Path(__file__).resolve().parent
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ.setdefault(k,'1')
src=open(HERE/'experiment.py').read()
# reuse the paper's own data preparation unchanged, up to model fitting
prep=src[:src.index("small=make_pipeline(")].replace("Path(__file__).resolve().parent","HERE").replace("threadpool_limits(1)","")
exec(prep)
def mk_ridge(): return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=10.0))
def mk_boost(**k):
    d=dict(max_iter=150,max_leaf_nodes=31,learning_rate=.08,l2_regularization=1.,early_stopping=False,random_state=42);d.update(k)
    return HistGradientBoostingRegressor(**d)
