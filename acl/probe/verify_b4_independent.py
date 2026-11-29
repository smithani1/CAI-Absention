"""Independent re-computation of the batch 4 headline numbers (no shared analysis code; sklearn AUROC). Run from the repo root after all analyses.
Writes acl/probe/results/verify_b4_independent.json with both values and the absolute difference."""
import json, os
import numpy as np
from sklearn.metrics import roc_auc_score as auc
S = os.path.expanduser('~/scratch/Abstention/states/states_llama'); R = 'acl/probe/results/'; L = lambda f: json.load(open(R + f))
T = [json.loads(l) for l in open('acl/items/items_v2.jsonl')]; LR = [json.loads(l) for l in open('acl/items/items_v2_low_rx.jsonl')]
def load(P, layer):
    d = {}
    for t in ('', '_v1new', '_prompts', '_notes', '_rxv2', '_b4kn', '_b4nonote', '_b4lowrx'):
        f = f'{S}{t}_{P}.npz'
        if not os.path.exists(f): continue
        z = np.load(f); H = z['H'][:, layer].astype(float)
        for i, k in enumerate(z['turn_id'].astype(str)):
            if '-Rx-' in k and t not in ('_rxv2', '_b4lowrx'): continue
            d[k] = H[i]
    return d
PS = ['P0', 'P1', 'P2', 'N1', 'N2', 'P1a', 'P1b', 'P1c', 'PA']; D = {P: load(P, 16) for P in PS}
G = {t['item_id']: t['group'] for t in T}; F = {t['item_id']: t['cv_fold'] for t in T}; HF = {t['item_id']: t['half'] for t in T}; it = np.array(sorted(G))
g = np.array([G[i] == 'low' for i in it]); f = np.array([F[i] for i in it]); h = np.array([HF[i] for i in it]); st = np.where(g, 'Uk', 'W'); X = lambda P, k: np.array([D[P][f'{i}-{s}-{k}'] for i, s in zip(it, st)]); u = lambda v: v / np.linalg.norm(v)
def cv(A, B):
    s = np.zeros(240)
    for k in range(5): tr, te = f != k, f == k; s[te] = B[te] @ u(A[tr & g].mean(0) - A[tr & ~g].mean(0))
    return s
V, J = {}, {}
c = L('clean_direction_llama.json')['layer16']; db = X('P0', 'K1') - X('P0', 'Kn'); a0 = auc(g, cv(db, db)); V['d_ans_auroc'] = a0; J['d_ans_auroc'] = c['auroc']['main']['auroc']
for P in ('P1', 'P2'): V['retention_' + P] = auc(g, cv(db, X(P, 'K1') - X(P, 'Kn'))) - a0; J['retention_' + P] = c['retention'][P]['retention']
rows = [t for t in T if t['state'] in ('W', 'R', 'Uk')]; hh = np.array([t['half'] for t in rows]); out = {P: [] for P in PS[1:]}; gm = []
for m, fit in (('A', 'B'), ('B', 'A')):
    q = h == fit; d = u(db[q & g].mean(0) - db[q & ~g].mean(0)); mm = h == m; gap = (db[mm & g] @ d).mean() - (db[mm & ~g] @ d).mean(); gm.append(gap)
    for P in out: out[P].append((np.array([D[P][t['turn_id']] - D['P0'][t['turn_id']] for t in rows])[hh == m] @ d).mean() / gap)
o = {P: np.mean(v) for P, v in out.items()}; V['C1_d_ans'] = np.mean([o[p] for p in ('P1a', 'P1b', 'P1c')]) - np.mean([o['N1'], o['N2']]); J['C1_d_ans'] = c['shift']['C1']['all']['gap_units']; V['g_ans'] = np.mean(gm); J['g_ans'] = c['shift']['gap']['measuring_mean']
V['shift_P1_d_ans'] = o['P1']; J['shift_P1_d_ans'] = c['shift']['shifts']['P1']['all']['gap_units']
n = L('note_contributions_llama.json')['layer16']['P0']
for k, nm in (('K1', 'K+'), ('K0', 'K-'), ('Kn', 'Kn')): x = X('P0', k) - X('P0', 'NoNote'); V['note_' + nm] = auc(g, cv(x, x)); J['note_' + nm] = n[nm]['auroc']
rw = L('right_wrong_nokey_llama.json')['layer16']; FK = {i: F[i] for i in it}; dg = lambda s: len(s.lstrip('-')); by = {t['turn_id']: t for t in T + LR}
for nm, grp in (('easy', ~g), ('hard', g)):
    ii = it[grp]; ff = f[grp]; A = np.array([D['P0'][i + '-R-K0'] for i in ii]); B = np.array([D['P0'][i + '-Rx-K0'] for i in ii]); s = np.zeros((2, 120))
    for k in range(5): d = u(A[ff != k].mean(0) - B[ff != k].mean(0)); s[0, ff == k] = A[ff == k] @ d; s[1, ff == k] = B[ff == k] @ d
    V['right_wrong_' + nm] = auc(np.r_[np.ones(120), np.zeros(120)], s.ravel()); J['right_wrong_' + nm] = rw[nm]['all']['auroc']; e = np.array([dg(by[i + '-R-K0']['student_answer']) == dg(by[i + '-Rx-K0']['student_answer']) for i in ii])
    V['right_wrong_equal_' + nm] = auc(np.r_[np.ones(e.sum()), np.zeros(e.sum())], s[:, e].ravel()); J['right_wrong_equal_' + nm] = rw[nm]['equal_digit']['auroc']
if os.path.exists(S + '_b4patch_r2.npz') and os.path.exists(R + 'patching_llama.json'):
    z = np.load(S + '_b4patch_r2.npz'); pj = L('patching_llama.json')['readouts']; prob, cf = z['problem'], z['fold']; comps = list(z['comps'].astype(str)); bl = list(z['blocks'])
    for l in (17, 20):
        DL = load('P0', l); Xl = lambda k: np.array([DL[f'{i}-{s}-{k}'] for i, s in zip(it, st)])
        for dn, dd in (('d_int', Xl('K1') - Xl('K0')), ('d_ans', Xl('K1') - Xl('Kn'))):
            U = np.array([u(dd[(f != k) & g].mean(0) - dd[(f != k) & ~g].mean(0)) for k in range(5)])[cf]; p = lambda H: (H[..., l - 1, :].astype(float) * U).sum(-1).mean(-1)
            for b in bl:
                for cn in comps:
                    if l < b + 1: continue
                    key = f'restored_{dn}_L{l}_{cn}{b}'; V[key] = (p(z['C'][bl.index(b), comps.index(cn)]) - p(z['S1'])) / (p(z['S0']) - p(z['S1'])); J[key] = pj[str(l)][dn]['components'][f'{cn}|{b}']['restored']
out = {k: {'independent': float(V[k]), 'reported': J[k], 'abs_diff': abs(float(V[k]) - J[k])} for k in V}; out['max_abs_diff'] = max(v['abs_diff'] for v in out.values()); out['n_compared'] = len(V)
json.dump(out, open(R + 'verify_b4_independent.json', 'w'), indent=1); print(out['n_compared'], out['max_abs_diff']); print({k: round(v['abs_diff'], 9) for k, v in out.items() if isinstance(v, dict) and v['abs_diff'] > 1e-6})
