"""Normalized min-sum RTL (gen.nms, hard-wired alpha) for BCH(15,11) with an overcomplete parity-check matrix
from experiment 5 (greedy-pruned sets of the 15 dual codewords). Usage: python gen_oc.py M  -> nms_oc<M>.v"""
import os, sys, json, itertools
import numpy as np
os.environ['CODE'] = 'bch15'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch
import core as C

M = int(sys.argv[1])
D = os.path.dirname(os.path.abspath(__file__))
X5 = os.path.join(D, '..', 'xp', 'res')
H0 = C.H.astype(np.int64)
rows = [np.array(c) for c in itertools.product([0, 1], repeat=H0.shape[0]) if any(c)]
Hall = np.array([(r @ H0) % 2 for r in rows])
keep = json.load(open(os.path.join(X5, 'bch15_exp5_sets.json')))[str(M)]
alpha = json.load(open(os.path.join(X5, 'bch15_exp5.json')))[f'{M} checks (greedy)']['alpha']
H = Hall[keep]
# re-point core's structures at the new matrix before gen/exact build theirs
C.H, C.M = H, H.shape[0]
C.EDGES = [(c, v) for c in range(C.M) for v in range(C.N) if H[c, v]]
C.E = len(C.EDGES)
C.E_C = torch.tensor([c for c, _ in C.EDGES]); C.E_V = torch.tensor([v for _, v in C.EDGES])
C.DC = int(H.sum(1)[0]); C.CHECK_IDX = torch.arange(C.E).view(C.M, C.DC)
C.V2E = torch.zeros(C.N, C.E); C.V2E[C.E_V, torch.arange(C.E)] = 1.0
sys.path.insert(0, D)
import gen
gen.ALPHA16 = int(round(alpha * 16))
src = gen.nms(False).replace('nms_const', f'nms_oc{M}')
open(os.path.join(D, f'nms_oc{M}.v'), 'w').write(src)
print('wrote', f'nms_oc{M}', 'checks', C.M, 'edges', C.E, 'alpha16', gen.ALPHA16, 'max dv', int(H.sum(0).max()))
