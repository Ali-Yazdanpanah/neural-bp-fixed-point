"""Evaluate the trained variants for experiments 1, 2, 4 and 7 (CODE env) -> res/<code>_eval.json.
All decoders run through exact.decode_x (same fixed-point model as the RTL) unless named 'core'."""
import os, json, time, torch
import xp

C, X = xp.C, xp.X
P = lambda n: xp.load_p(os.path.join(xp.HERE, 'res', f'{xp.CODE}_{n}.json'))
os.chdir(os.path.join(xp.HERE, '..')); full0 = X.load('ms'); os.chdir(xp.HERE)
W = lambda n: xp.build_W(n.split('_')[0] if n != 'full0' else 'full', full0 if n == 'full0' else P(n))
log = open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_eval.log'), 'a')
SN = {'bch15': [5.0, 6.0, 7.0], 'bch63': [5.0, 5.5, 6.0, 6.5]}[xp.CODE]
out = {}
t0 = time.time()

# ---- Experiments 1 and 2 at 6 bits: parameterisation ladder and shift-and-add weights
names2 = {'One alpha (g1)': 'g1', 'Alpha per iteration (it)': 'it', 'Alpha per iteration and bit degree (deg)': 'deg',
          'Weight per message and iteration (edge)': 'edge', 'Paper structure, float-trained (full)': 'full0',
          'Paper structure, <= 2 CSD digits': 'full_csd2', 'Paper structure, 1 CSD digit (power of two)': 'full_csd1',
          'Paper structure, QAT at 6 bits': 'full_qat6'}
decs = {k: xp.dec_W(W(n), 6, 1, True) for k, n in names2.items()}
decs['Normalized MS (core, cfg alpha)'] = xp.dec_nms(json.load(open(f'../cfg_{xp.CODE}.json'))['alpha'], 6, 1)
res = xp.evaluate(decs, SN, ref='One alpha (g1)', min_fe=500, ckpt=xp.CK('eval12'))
out['exp12'] = {k: {'db': xp.db_at(v), 'params': xp.n_params(names2[k].split('_')[0].replace('full0', 'full'))
                    if k in names2 else 1, 'points': v} for k, v in res.items()}
print('exp12', {k: v['db'] for k, v in out['exp12'].items()}, round(time.time() - t0), file=log, flush=True)
json.dump(out, open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_eval.partial.json'), 'w'), indent=1)

# ---- Experiment 4 at 4 bits (frac 0): QAT vs post-training quantisation vs re-tuned normalized min-sum
torch.manual_seed(9)
cw = C.random_codewords(100_000 if xp.CODE == 'bch15' else 40_000); l = C.channel(cw, 6.0)
grid = [(((xp.dec_nms(a / 16, 4, f)(l) < 0).float() != cw).float().mean().item(), a / 16, f)
        for a in range(3, 17) for f in (0, 1)]
_, a4, f4 = min(grid)
decs = {'Normalized MS 4-bit, alpha re-tuned': xp.dec_nms(a4, 4, f4),
        'Paper structure 4-bit, post-training quantised': xp.dec_W(W('full0'), 4, 0, True),
        'Paper structure 4-bit, QAT': xp.dec_W(W('full_qat4'), 4, 0, True),
        'Alpha per iteration 4-bit, post-training quantised': xp.dec_W(W('it'), 4, 0, True),
        'Alpha per iteration 4-bit, QAT': xp.dec_W(W('it_qat4'), 4, 0, True),
        'One alpha 6-bit (reference)': xp.dec_W(W('g1'), 6, 1, True)}
res = xp.evaluate(decs, SN, ref='Normalized MS 4-bit, alpha re-tuned', min_fe=500, ckpt=xp.CK('eval4'))
out['exp4'] = {k: {'db': xp.db_at(v), 'points': v} for k, v in res.items()}
out['exp4']['_nms4'] = {'alpha': a4, 'frac': f4}
print('exp4', {k: v.get('db') for k, v in out['exp4'].items()}, round(time.time() - t0), file=log, flush=True)
json.dump(out, open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_eval.partial.json'), 'w'), indent=1)


# ---- Experiment 7: loss weighting over iterations -> average iterations with early termination
def avg_iters(Wx, snr, n):
    torch.manual_seed(13)
    cw = C.random_codewords(n); l = C.channel(cw, snr)
    with torch.no_grad():
        outs = X.decode_x(l, 'ms', Wx, qbits=6, qfrac=1, wq=True, ret_all=True)
    it = torch.full((n,), float(len(outs)))
    for t in reversed(range(len(outs))):
        it = torch.where(C.syndrome_ok((outs[t] < 0).float()), torch.tensor(t + 1.0), it)
    return round(it.mean().item(), 4)


names7 = {'Multiloss, equal weights': 'it', 'Loss weighted to early iterations (16:8:4:2:1)': 'it_front',
          'Loss on last iteration only': 'it_last'}
res = xp.evaluate({k: xp.dec_W(W(n), 6, 1, True) for k, n in names7.items()}, SN,
                  ref='Multiloss, equal weights', min_fe=500, ckpt=xp.CK('eval7'))
out['exp7'] = {k: {'db': xp.db_at(v), 'points': v,
                   'avg_iterations': {s: avg_iters(W(names7[k]), s, 100_000 if xp.CODE == 'bch15' else 20_000)
                                      for s in SN}} for k, v in res.items()}
print('exp7', {k: (v['db'], v['avg_iterations']) for k, v in out['exp7'].items()}, round(time.time() - t0),
      file=log, flush=True)
json.dump(out, open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_eval.partial.json'), 'w'), indent=1)
print('done', round(time.time() - t0), file=log, flush=True)
os.replace(os.path.join(xp.HERE, 'res', f'{xp.CODE}_eval.partial.json'), os.path.join(xp.HERE, 'res', f'{xp.CODE}_eval.json'))
