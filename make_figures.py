"""Regenerate the figures of the revised paper from the saved results."""
import json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
m=pd.read_csv(P/'results/metrics.csv').set_index('method');q=m.loc['Volatility 2pct','heavy_fraction']
st=pd.read_csv(P/'results/station_metrics.csv').pivot(index='station',columns='method')
J=json.loads((P/'results/revision.json').read_text());S=J['select'];X=J['static'];BT=J['batch']
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
f,a=plt.subplots(figsize=(3.3,2.6))
for x_,y_,l,c,k in[(BT['persistence'][0],X['P']['test']['mae'],'Persistence','#1f77b4','o'),(BT['ridge'][0],X['R']['test']['mae'],'Ridge','#ff7f0e','s'),(BT['boosting'][0],X['B']['test']['mae'],'Boosting','#2ca02c','^'),(BT['RB_gate_first'][0],S['RB0.02']['mae'],'Ridge–boosting gate, 2%','#d62728','D'),(BT['tuned'][0],X['T']['test']['mae'],'Tuned boosting','#555555','v'),(BT['PT_wrapper'][0],S['PT0.02']['mae'],'Persistence–tuned gate, 2%','#9467bd','P'),(BT['PT5_wrapper'][0],S['PT0.05']['mae'],'Persistence–tuned gate, 5%','#8c564b','X')]:a.scatter(x_,y_,s=30,c=c,marker=k,label=l)
a.set(xscale='log',xlabel='Median test batch time (ms, log scale)',ylabel='Test MAE (µg/m³)',ylim=(9.2,10.35));a.legend(fontsize=6,frameon=False,loc='lower left');f.tight_layout();f.savefig(P/'fig1_runtime.png',dpi=400)
f,a=plt.subplots(figsize=(3.3,2.45));d=st['mae']['Volatility 2pct']-st['mae']['Always boosting']
a.barh(d.index[::-1],d.values[::-1],color='#356a8c');a.set_xlabel('Cascade MAE minus boosting MAE (µg/m³)');a.tick_params(axis='y',labelsize=7);f.tight_layout();f.savefig(P/'fig2_stations.png',dpi=400)
f,a=plt.subplots(figsize=(3.3,2.3));x=np.linspace(0,.3,50)
a.plot(x,100*(1-q-x));a.axhline(0,color='k',lw=.7);a.axvline(1-q,color='#8d4938',ls='--');a.text(1-q+.005,12,'break-even\nρ = 0.172',fontsize=7,color='#8d4938')
a.set(xlabel='Assumed energy ratio ρ\n(cheap model plus routing) / heavy model',ylabel='Modeled energy\nreduction (%)');f.tight_layout();f.savefig(P/'fig3_energy.png',dpi=400)
