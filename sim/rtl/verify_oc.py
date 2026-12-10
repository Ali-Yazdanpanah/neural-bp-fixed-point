"""Bit-exact check of nms_oc<M>.v against experiment 5's normalized min-sum model (same matrix, same alpha)."""
import os, sys, json, itertools, numpy as np, torch
os.environ['CODE'] = 'bch15'
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D); sys.path.insert(0, os.path.join(D, '..', 'xp'))
import verify as V
import importlib.util
spec = importlib.util.spec_from_file_location('e5', os.path.join(D, '..', 'xp', 'exp5.py'))
M = int(sys.argv[1]); FR = int(sys.argv[2])
src = open(spec.origin).read().split("torch.manual_seed(5)")[0]       # definitions only, no design-set run
e5 = type(sys)('e5'); exec(compile(src, spec.origin, 'exec'), e5.__dict__)
C = e5.C
H0 = C.H.astype(np.int64)
Hall = np.array([(np.array(c) @ H0) % 2 for c in itertools.product([0, 1], repeat=4) if any(c)])
keep = json.load(open(os.path.join(D, '..', 'xp', 'res', 'bch15_exp5_sets.json')))[str(M)]
alpha = json.load(open(os.path.join(D, '..', 'xp', 'res', 'bch15_exp5.json')))[f'{M} checks (greedy)']['alpha']
S = e5.struct(Hall[keep]); E = S['E']
torch.manual_seed(4); rep = {}
for snr in [2.0, 4.0, 6.0]:
    cw = C.random_codewords(FR); l = C.channel(cw, snr)
    li = (C.quant(torch.clamp(l, -1e3, 1e3), 6, 1) * 2).round().int().tolist()
    lq = C.quant(torch.clamp(l, -1e3, 1e3), 6, 1)
    exe = V.build(f'nms_oc{M}', [('l', 6), ('cv', 6)], [('cvn', 6), ('o', 10)])
    cv_r = [[0] * E for _ in range(FR)]; cv_m = torch.zeros(FR, E); bad = 0
    q = lambda x: C.quant(x, 6, 1)
    for t in range(5):
        out = V.run(exe, [(li, 6), (cv_r, 6)])
        cv_r = V.unpack([o[0] for o in out], E, 6).tolist(); o_r = V.unpack([o[1] for o in out], 15, 10)
        wcv = q(cv_m * alpha); vc = q((lq + wcv @ S['v2e'].T)[:, S['ev']] - wcv)
        g = vc[:, S['chk']]; sg = torch.where(g >= 0, 1.0, -1.0); sp = sg.prod(-1, keepdim=True) * sg
        a = g.abs(); m1, i1 = a.min(-1, keepdim=True); m2 = a.scatter(-1, i1, float('inf')).min(-1, keepdim=True).values
        cv_m = (sp * torch.where(torch.arange(S['dc']) == i1, m2, m1)).reshape(FR, E)
        o_m = lq + q(cv_m * alpha) @ S['v2e'].T
        bad += int((o_r != (o_m * 2).round().int()).any(1).sum())
    rep[snr] = bad
print(f'nms_oc{M}', rep)
