"""Experiment 3 follow-up: store the learned 3-bit alphabet's levels and thresholds on a 1/4 grid (2 fractional
bits, the RTL format) and check the error rate is unchanged. -> res/bch15_exp3_q.json"""
import os, sys, json, torch
import xp
src = open(os.path.join(xp.HERE, 'exp3.py')).read().split("torch.manual_seed(3)")[0]
e3 = type(sys)('e3'); exec(compile(src, 'exp3.py', 'exec'), e3.__dict__)
P = json.load(open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp3.json')))['_params']
r, th = torch.tensor(P['r']), torch.tensor(P['th'])
rq, thq = (r * 4).round() / 4, (th * 4).round() / 4
json.dump({'r_q4': (rq * 4).int().tolist(), 'th_q4': (thq * 4).int().tolist()},
          open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp3_qparams.json'), 'w'))
res = xp.evaluate({'float levels': lambda l: e3.fa_decode(l, r, th), 'levels on 1/4 grid': lambda l: e3.fa_decode(l, rq, thq)},
                  [5.0, 6.0, 7.0], ref='float levels', min_fe=500, ckpt=xp.CK('exp3_q'))
json.dump({k: {'db': xp.db_at(v), 'points': v} for k, v in res.items()},
          open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp3_q.json'), 'w'), indent=1)
print({k: (xp.db_at(v), {s: (p['ber'], p['z_vs_ref']) for s, p in v.items()}) for k, v in res.items()})
