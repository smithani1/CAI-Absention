"""Independent re-computation of the PT1-PT4 statistics (no shared analysis code; sklearn AUROC). Run from the repo root.
Writes acl/probe/results/verify_b3_independent.json with both values and the absolute difference."""
import json,numpy as np
from sklearn.metrics import roc_auc_score as auc
S='/home/hice1/smithani6/scratch/Abstention/states/states_llama'
import os
T=[json.loads(l) for l in open('acl/items/items_v2.jsonl')]
def load(P):
    d={}
    for t in ('','_v1new','_prompts','_notes','_rxv2'):
        f=f'{S}{t}_{P}.npz'
        if not os.path.exists(f): continue
        z=np.load(f);H=z['H'][:,16].astype(float)
        for i,k in enumerate(z['turn_id'].astype(str)):
            if '-Rx-' in k and t!='_rxv2': continue
            d[k]=H[i]
    return d
D={P:load(P) for P in ('P0','P1','N1','N2','P1a','P1b','P1c','PA')}
G={t['item_id']:t['group'] for t in T};F={t['item_id']:t['cv_fold'] for t in T};HF={t['item_id']:t['half'] for t in T}
it=np.array(sorted(G));g=np.array([G[i]=='low' for i in it]);f=np.array([F[i] for i in it]);h=np.array([HF[i] for i in it]);st=np.where(g,'Uk','W')
X=lambda P,k:np.array([D[P][f'{i}-{s}-{k}'] for i,s in zip(it,st)])
u=lambda v:v/np.linalg.norm(v)
def cv(A,B):
    s=np.zeros(240)
    for k in range(5):
        tr=f!=k;te=f==k;d=u(A[tr&g].mean(0)-A[tr&~g].mean(0));s[te]=B[te]@d
    return s
dk=X('P0','K1')-X('P0','K0');dk1=X('P1','K1')-X('P1','K0');dn=X('P0','Kn')-X('P0','K0');db=X('P0','K1')-X('P0','Kn')
a0,a1=auc(g,cv(dk,dk)),auc(g,cv(dk,dk1));V={'PT1_retention':a1-a0}
V['PT2_A'],V['PT2_B']=auc(g,cv(dk,dn)),auc(g,cv(db,db))
rows=[t for t in T if t['state'] in('W','R','Uk')];hh=np.array([t['half'] for t in rows])
sh={P:np.array([D[P][t['turn_id']]-D['P0'][t['turn_id']] for t in rows]) for P in D if P!='P0'}
out={P:[] for P in sh}
for m,fit in(('A','B'),('B','A')):
    q=h==fit;d=u(dk[q&g].mean(0)-dk[q&~g].mean(0));mm=h==m;gap=(dk[mm&g]@d).mean()-(dk[mm&~g]@d).mean()
    for P in sh: out[P].append((sh[P][hh==m]@d).mean()/gap)
o={P:np.mean(v) for P,v in out.items()};V['PT3_C1']=np.mean([o[p] for p in('P1a','P1b','P1c')])-np.mean([o['N1'],o['N2']])
w={}
hi=it[~g];ff=f[~g]
for P in('P0','P1'):
    s=np.zeros((2,120))
    for k in range(5):
        tr=ff!=k;R=np.array([D['P0'][i+'-R-K1'] for i in hi]);Q=np.array([D['P0'][i+'-Rx-K1'] for i in hi]);d=u(R[tr].mean(0)-Q[tr].mean(0))
        s[0,ff==k]=[D[P][i+'-R-K1']@d for i in hi[ff==k]];s[1,ff==k]=[D[P][i+'-Rx-K1']@d for i in hi[ff==k]]
    w[P]=auc(np.r_[np.ones(120),np.zeros(120)],s.ravel())
V['PT4_retention']=w['P1']-w['P0']
R='acl/probe/results/';L=lambda f:json.load(open(R+f))
J={'PT1_retention':L('interaction_transfer_llama.json')['primary']['PT1_P1']['retention'],'PT2_A':L('placebo_note_llama.json')['primary']['PT2_P0']['PT2_inputs']['A'],
   'PT2_B':L('placebo_note_llama.json')['primary']['PT2_P0']['PT2_inputs']['B'],'PT3_C1':L('prompt_controls_llama.json')['primary']['PT3']['gap_units'],'PT4_retention':L('correct_direction_v2_llama.json')['primary']['PT4_P1']['retention']}
out={k:{'independent':float(V[k]),'reported':J[k],'abs_diff':abs(float(V[k])-J[k])} for k in V}
out['max_abs_diff']=max(v['abs_diff'] for v in out.values());json.dump(out,open(R+'verify_b3_independent.json','w'),indent=1);print(json.dumps(out,indent=1))
