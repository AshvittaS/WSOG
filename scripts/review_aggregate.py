import json,glob,numpy as np,sys
R='runs/review/'
np.set_printoptions(linewidth=200)
for kind in ('digits','upper'):
    fs=sorted(glob.glob(R+f'{kind}_seed*.json')); D=[json.load(open(f)) for f in fs]
    print(f'== {kind}: {len(D)} seeds')
    for m in ('wsog_transductive','simclr_spectral_kaggle_ckpt','hog_kmeans','hog_gmm'):
        a=np.array([d[m]['acc'] for d in D]); n=np.array([d[m]['nmi'] for d in D])
        print(f'{m:30s} acc {a.mean():.3f}±{a.std(ddof=1):.3f}  nmi {n.mean():.3f}±{n.std(ddof=1):.3f}')
    rm=np.array([[r['nmi'] for r in d['round_metrics']] for d in D]); ra=np.array([[r['acc'] for r in d['round_metrics']] for d in D])
    print('per-round NMI mean',rm.mean(0).round(4),' per-seed SD of final',rm[:,-1].std(ddof=1).round(4))
    print('|NMI r3 - r2| per seed',np.abs(rm[:,3]-rm[:,2]).round(4),' |r2-r1|',np.abs(rm[:,2]-rm[:,1]).round(4),' r1-r0',(rm[:,1]-rm[:,0]).round(4))
    print('per-round ACC mean',ra.mean(0).round(4))
    C=sum(np.array(d['confusion_wsog']) for d in D); S=sum(np.array(d['confusion_simclr_spectral']) for d in D)
    print('recall wsog  ',np.round(np.diag(C)/C.sum(1),2)); print('recall simclr',np.round(np.diag(S)/S.sum(1),2))
    pc=np.mean([d['wsog_edge_purity_per_class'] for d in D],0); print('wsog edge purity per class',pc.round(2), 'between-class frac',np.mean([d['between_class_edge_frac'] for d in D]).round(3))
    if kind=='digits':
        off=C-np.diag(np.diag(C)); idx=np.dstack(np.unravel_index(np.argsort(-off.ravel())[:8],off.shape))[0]
        print('WSOG top confusions (true,pred,count):',[(int(i),int(j),int(off[i,j])) for i,j in idx])
        off=S-np.diag(np.diag(S)); idx=np.dstack(np.unravel_index(np.argsort(-off.ravel())[:8],off.shape))[0]
        print('SimCLR top confusions:',[(int(i),int(j),int(off[i,j])) for i,j in idx])
        print('WSOG confusion\n',C)
    else:
        cl=D[0]['classes']; r=np.diag(C)/C.sum(1); o=np.argsort(r)
        print('worst WSOG classes',[(cl[i].split('/')[1],round(r[i],2)) for i in o[:6]])
        rs=np.diag(S)/S.sum(1); print('same classes under SimCLR',[(cl[i].split('/')[1],round(rs[i],2)) for i in o[:6]])
