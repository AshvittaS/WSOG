"""Paired component ablations from the stored 5-seed FEMNIST runs (no new compute)."""
import json,glob,re,numpy as np
from scipy import stats
D={}
for f in glob.glob('runs/femnist/*_seed*/results.json'):
    ds,s=re.match(r'(.+)_seed(\d+)',f.split('/')[2]).groups(); r=json.load(open(f))
    for k,v in {**r['baselines'],**r['ogsc']}.items(): D.setdefault(ds,{}).setdefault(k,{})[int(s)]=v
for f in glob.glob('runs/femnist/*_seed*/deep.json'):
    ds,s=re.match(r'(.+)_seed(\d+)',f.split('/')[2]).groups()
    for k,v in json.load(open(f)).items(): D[ds].setdefault(k,{})[int(s)]=v
PAIRS=[('orbit alignment (graph, no writers)','ogsc','ogsc_euclid_graph'),
 ('writer sync, inductive','wsog','ogsc'),
 ('writer sync, transductive','wsog_transductive','ogsc_transductive'),
 ('transduction (with writer sync)','wsog_transductive','wsog'),
 ('orbit graph vs flat pixel k-means','ogsc','pixel_kmeans'),
 ('writer-synced orbit graph vs SimCLR spectral','wsog','simclr_spectral'),
 ('wsog_transductive vs SimCLR spectral','wsog_transductive','simclr_spectral')]
out=['# Paired component ablations (FEMNIST real writers, 5 seeds, test writers unseen)','',
 'Delta = first minus second. t-test is paired over 5 seeds; with n=5 treat p<0.05 as suggestive only.','']
for ds in ('upper','digits'):
    out+=[f'## {ds}','','| component (A vs B) | dNMI mean | SE | dACC mean | W/T/L (NMI) | paired t p |','|---|---|---|---|---|---|']
    for name,a,b in PAIRS:
        S=sorted(set(D[ds][a])&set(D[ds][b]))
        dn=np.array([D[ds][a][s]['nmi']-D[ds][b][s]['nmi'] for s in S]); da=np.array([D[ds][a][s]['acc']-D[ds][b][s]['acc'] for s in S])
        p=stats.ttest_1samp(dn,0).pvalue if len(S)>2 else float('nan')
        out.append(f'| {name} ({a} vs {b}) | {dn.mean():+.3f} | {dn.std(ddof=1)/np.sqrt(len(dn)):.3f} | {da.mean():+.3f} | {(dn>0).sum()}/{(dn==0).sum()}/{(dn<0).sum()} | {p:.3f} |')
    out.append('')
open('docs/analysis/ABLATIONS.md','w').write('\n'.join(out)); print('\n'.join(out))
