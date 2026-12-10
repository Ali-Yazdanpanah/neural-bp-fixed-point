"""Experiment 3: learned 3-bit message alphabet (sign + 2-bit magnitude index), RCQ / finite-alphabet style.
Check node: min-sum directly on magnitude indices (exact for any monotone alphabet: only order matters).
Bit node, iteration t: reconstruct each incoming index k to a learned level r_t[k], add the 6-bit channel
LLR, then requantise the extrinsic sum to an index with learned thresholds th_t. 6 parameters per iteration.
Parameters are found by coordinate search on the bit error rate of a fixed noise set (no gradients needed).
Compared with uniform 3-, 4- and 6-bit normalized min-sum (best alpha and fractional split for each).
Usage: CODE=... python exp3.py -> res/<code>_exp3.json"""
import os, json, time, math, torch
import xp

C = xp.C
T = xp.ITERS
DSNR = [5.5, 6.5] if xp.CODE == 'bch15' else [5.5, 6.0]
NFR = 100_000 if xp.CODE == 'bch15' else 30_000
log = open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp3.log'), 'a')


def fa_decode(l, r, th, ret_all=False):
    """r: (T, L) reconstruction levels for indices 1..L (index 0 -> 0); th: (T, L) thresholds.
    L = 3 is a 3-bit message (sign + 2 bits), L = 7 a 4-bit one. Channel LLRs stay 6-bit."""
    B = l.shape[0]
    lq = C.quant(torch.clamp(l, -1e3, 1e3), 6, 1)
    ci = torch.zeros(B, C.E, dtype=torch.long); cs = torch.ones(B, C.E)     # check->bit index, sign
    final, done = None, torch.zeros(B, dtype=torch.bool)
    for t in range(T):
        lev = torch.cat([torch.zeros(1), r[t]])
        val = cs * lev[ci]                                    # reconstructed check messages
        tot = lq + val @ C.V2E.T
        ext = tot[:, C.E_V] - val
        mag = (ext.abs()[..., None] >= th[t]).sum(-1)         # 0..L
        sgn = torch.where(ext >= 0, 1.0, -1.0)
        g, gs = mag[:, C.CHECK_IDX], sgn[:, C.CHECK_IDX]
        sp = gs.prod(-1, keepdim=True) * gs
        m1, i1 = g.min(-1, keepdim=True)
        m2 = g.scatter(-1, i1, 99).min(-1, keepdim=True).values
        ci = torch.where(torch.arange(C.DC) == i1, m2, m1).reshape(B, C.E)
        cs = sp.reshape(B, C.E)
        lev_o = torch.cat([torch.zeros(1), r[min(t + 1, T - 1)]])
        o = lq + (cs * lev_o[ci]) @ C.V2E.T
        ok = C.syndrome_ok((o < 0).float()) & ~done
        final = o.clone() if final is None else torch.where((~done)[:, None], o, final)
        done = done | ok
    return final


torch.manual_seed(3)
SETS = []
for s in DSNR:
    cw = C.random_codewords(NFR); SETS.append((cw, C.channel(cw, s)))


def objective(f):
    e = 0.0
    for cw, l in SETS:
        e += math.log10(max(1, int(((f(l) < 0).float() != cw).sum())))   # balance the two SNRs
    return e


CK = os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp3_progress.json')


def search(r, th, passes=2):
    start = 0
    if os.path.exists(CK):                         # resume after an interruption
        d = json.load(open(CK)); r, th, start = torch.tensor(d['r']), torch.tensor(d['th']), d['next']
    pos0 = json.load(open(CK)).get('pos', -1) if os.path.exists(CK) else -1
    best = objective(lambda l: fa_decode(l, r, th))
    for ps in range(start, passes):
        pos = -1
        for which in ['r', 'th']:
            for t in range(T):
                for k in range(r.shape[1]):
                    pos += 1
                    if ps == start and pos <= pos0:
                        continue
                    json.dump({'r': r.tolist(), 'th': th.tolist(), 'next': ps, 'pos': pos - 1}, open(CK, 'w'))
                    for f in [0.7, 0.85, 0.93, 1.07, 1.18, 1.4]:
                        R, TH = r.clone(), th.clone()
                        (R if which == 'r' else TH)[t, k] *= f
                        if not (TH[t, 0] < TH[t, 1] < TH[t, 2]) or not (R[t, 0] <= R[t, 1] <= R[t, 2]):
                            continue
                        v = objective(lambda l: fa_decode(l, R, TH))
                        if v < best - 1e-4:
                            best, r, th = v, R, TH
        json.dump({'r': r.tolist(), 'th': th.tolist(), 'next': ps + 1, 'pos': -1}, open(CK, 'w'))
        print('pass', ps, round(best, 4), r.tolist(), th.tolist(), file=log, flush=True)
    return r, th


def uniform(L, a, step):
    k = torch.arange(1, L + 1).float()
    return torch.stack([a * step * k] * T), torch.stack([step * (k - 0.5)] * T)


def best_uniform(L):
    """Uniform normalized min-sum with L magnitude levels (6-bit channel): best (alpha, step)."""
    best = None
    for step in [2.0, 1.5, 1.0, 0.75, 0.5, 0.25]:
        for a16 in range(4, 17):
            r, th = uniform(L, a16 / 16, step)
            v = objective(lambda l: fa_decode(l, r, th))
            if best is None or v < best[0]:
                best = (v, a16 / 16, step)
    return best


if __name__ == '__main__':
    t0 = time.time()
    UK = os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp3_uniform.json')
    if os.path.exists(UK):
        u3, u4 = json.load(open(UK))
    else:
        u3, u4 = best_uniform(3), best_uniform(7)
        json.dump([u3, u4], open(UK, 'w'))
    print('uniform', u3, u4, round(time.time() - t0), file=log, flush=True)
    r0, th0 = uniform(3, u3[1], u3[2])            # start from the best uniform 3-bit alphabet
    r, th = search(r0, th0)
    u6 = json.load(open(os.path.join(xp.HERE, '..', f'cfg_{xp.CODE}.json')))['alpha']
    json.dump({'r': r.tolist(), 'th': th.tolist(), 'u3': u3, 'u4': u4, 'u6': u6},
              open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp3_params.json'), 'w'))
    snrs = [4.0, 5.0, 6.0, 7.0] if xp.CODE == 'bch15' else [4.5, 5.0, 5.5, 6.0, 6.5]
    r3, t3 = uniform(3, u3[1], u3[2]); r4, t4 = uniform(7, u4[1], u4[2])
    decs = {'NMS 6-bit': xp.dec_nms(u6, 6, 1), 'NMS 4-bit uniform': lambda l: fa_decode(l, r4, t4),
            'NMS 3-bit uniform': lambda l: fa_decode(l, r3, t3),
            'Learned 3-bit alphabet': lambda l: fa_decode(l, r, th)}
    res = xp.evaluate(decs, snrs, ref='NMS 3-bit uniform', min_fe=500, ckpt=xp.CK('exp3_eval'))
    out = {k: {'db': xp.db_at(v), 'points': v} for k, v in res.items()}
    out['_params'] = {'r': r.tolist(), 'th': th.tolist(), 'u3': u3, 'u4': u4, 'u6': u6}
    json.dump(out, open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp3.json'), 'w'), indent=1)
    print('done', {k: v['db'] for k, v in out.items() if k[0] != '_'}, round(time.time() - t0), file=log, flush=True)
