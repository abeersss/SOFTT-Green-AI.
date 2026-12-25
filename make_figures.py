"""Regenerate the paper figures from the saved results."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
m=pd.read_csv(P/'results/metrics.csv').set_index('method')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42})
names=['Persistence','Ridge','Always boosting','Volatility 2pct']
fig,ax=plt.subplots(figsize=(3.45,2.3))
for name in names:
 r=m.loc[name];ax.scatter(r.batch_ms_median,r.mae,s=38,label=name)
ax.set(xlabel='Median test batch inference time (ms)',ylabel='Test MAE (µg/m³)');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(P/'runtime.pdf');fig.savefig(P/'runtime.png',dpi=200);plt.close(fig)
s=pd.read_csv(P/'results/station_metrics.csv').pivot(index='station',columns='method',values='mae')
fig,ax=plt.subplots(figsize=(3.45,2.65))
ax.barh(s.index,s['Volatility 2pct']-s['Always boosting'],color='#356a8c');ax.set(xlabel='Cascade MAE minus boosting MAE (µg/m³)');ax.tick_params(axis='y',labelsize=6);fig.tight_layout();fig.savefig(P/'stations.pdf');fig.savefig(P/'stations.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(3.45,2.2))
q=m.loc['Volatility 2pct','heavy_fraction'];rho=np.linspace(0,.3,100)
ax.plot(rho,100*(1-q-rho));ax.axhline(0,color='black',lw=.7);ax.axvline(1-q,color='#8d4938',ls='--');ax.set(xlabel='Assumed energy ratio ρ\n(cheap model plus routing) / heavy model',ylabel='Modeled energy\nreduction (%)');ax.xaxis.label.set_fontsize(8);fig.tight_layout();fig.savefig(P/'energy.pdf');fig.savefig(P/'energy.png',dpi=200);plt.close(fig)
