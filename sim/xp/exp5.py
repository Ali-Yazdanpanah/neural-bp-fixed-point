"""Experiment 5: overcomplete parity-check matrices, then pruning back down.
BCH codes are cyclic, so every cyclic shift of a parity check is also a parity check. More checks give the
decoder more (correlated) evidence at the cost of more check-node units and edges.
  BCH(15,11): all 15 non-zero dual codewords (weight 8); greedy pruning 15 -> 4 by BER.
  BCH(63,45): the 18 rows of the standard H, and 21/32/42/63 evenly spaced cyclic shifts.
Decoder: normalized min-sum, 5 iterations, 6-bit, alpha re-tuned for each matrix (more checks -> more
messages per bit -> smaller alpha). Cost proxy: check nodes and edges (LUTs scale ~linearly with edges).
Usage: CODE=... python exp5.py -> res/<code>_exp5.json"""
import os, json, math, time, itertools, numpy as np, torch
import xp

C = xp.C
T = xp.ITERS
log = open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp5.log'), 'a')


def struct(Hm):
    M, N = Hm.shape
    edges = [(c, v) for c in range(M) for v in range(N) if Hm[c, v]]
    dc = int(Hm.sum(1)[0]); assert all(Hm.sum(1) == dc)
    E = len(edges)
    ev = torch.tensor([v for _, v in edges])
    v2e = torch.zeros(N, E); v2e[ev, torch.arange(E)] = 1.0
    return {'M': M, 'E': E, 'dc': dc, 'ev': ev, 'chk': torch.arange(E).view(M, dc), 'v2e': v2e}


def nms(l, S, alpha, qbits=6, qfrac=1):
    B = l.shape[0]
    q = (lambda x: C.quant(x, qbits, qfrac)) if qbits else (lambda x: x)
    lq = q(torch.clamp(l, -1e3, 1e3))
    cv = torch.zeros(B, S['E'])
    final, done = None, torch.zeros(B, dtype=torch.bool)
    for t in range(T):
        wcv = q(cv * alpha)
        tot = lq + wcv @ S['v2e'].T
        vc = q(tot[:, S['ev']] - wcv)
        g = vc[:, S['chk']]
        sg = torch.where(g >= 0, 1.0, -1.0)
        sp = sg.prod(-1, keepdim=True) * sg
        a = g.abs(); m1, i1 = a.min(-1, keepdim=True)
        m2 = a.scatter(-1, i1, float('inf')).min(-1, keepdim=True).values
        cv = (sp * torch.where(torch.arange(S['dc']) == i1, m2, m1)).reshape(B, S['E'])
        o = lq + q(cv * alpha) @ S['v2e'].T
        ok = C.syndrome_ok((o < 0).float()) & ~done
        final = o.clone() if final is None else torch.where((~done)[:, None], o, final)
        done = done | ok
    return final


def overcomplete():
    H0 = C.H.astype(np.int64)
    if xp.CODE == 'bch15':
        rows = [np.array(c) % 2 for c in itertools.product([0, 1], repeat=H0.shape[0]) if any(c)]
        return H0, np.array([(np.array(r) @ H0) % 2 for r in rows])
    row = H0[0]
    return H0, np.array([np.roll(row, s) for s in range(C.N)])


torch.manual_seed(5)
DS = 6.0 if xp.CODE == 'bch15' else 6.0
NF = 100_000 if xp.CODE == 'bch15' else 40_000
cw_d = C.random_codewords(NF); l_d = C.channel(cw_d, DS)


def ber_design(S, a):
    return ((nms(l_d, S, a) < 0).float() != cw_d).float().mean().item()


def tune(S):
    best = min((ber_design(S, a16 / 16), a16 / 16) for a16 in range(2, 17))
    return best[1], best[0]


if __name__ == '__main__':
    t0 = time.time()
    H0, Hall = overcomplete()
    sets = {}
    if xp.CODE == 'bch15':
        ck = os.path.join(xp.HERE, 'res', 'bch15_exp5_progress.json')
        if os.path.exists(ck):                     # resume after an interruption
            sets = {int(m): tuple(v) for m, v in json.load(open(ck)).items()}
            keep = list(sets[min(sets)][0]); a = sets[min(sets)][1]
        else:
            keep = list(range(len(Hall)))
            S = struct(Hall); a, b = tune(S)
            sets[len(keep)] = (keep[:], a, b)
        while len(keep) > 4:                       # greedy: drop the check whose removal hurts least
            cand = []
            for i in keep:
                k2 = [j for j in keep if j != i]
                if np.linalg.matrix_rank(Hall[k2]) < 4:
                    continue
                cand.append((ber_design(struct(Hall[k2]), a), i))
            _, drop = min(cand)
            keep.remove(drop)
            a, b = tune(struct(Hall[keep]))
            sets[len(keep)] = (keep[:], a, b)
            json.dump({m: list(v) for m, v in sets.items()}, open(ck, 'w'))
            print(len(keep), a, b, round(time.time() - t0), file=log, flush=True)
        mats = {f'{m} checks (greedy)': Hall[k] for m, (k, _, _) in sets.items()}
    else:
        mats = {'18 checks (standard H)': H0}
        for m in [21, 32, 42, 63]:
            idx = sorted(set(int(round(i * C.N / m)) % C.N for i in range(m)))
            mats[f'{len(idx)} checks (shifts)'] = Hall[idx]
    mats_s = {k: struct(v) for k, v in mats.items()}
    AK = xp.CK('exp5_alphas.json')
    alphas = json.load(open(AK)) if os.path.exists(AK) else {}
    for k, S in mats_s.items():
        if k not in alphas:
            alphas[k] = tune(S)[0]; json.dump(alphas, open(AK, 'w'))
    print('alphas', alphas, round(time.time() - t0), file=log, flush=True)
    snrs = [4.0, 5.0, 6.0, 7.0] if xp.CODE == 'bch15' else [4.5, 5.0, 5.5, 6.0, 6.5]
    ref = '4 checks (greedy)' if xp.CODE == 'bch15' else '18 checks (standard H)'
    if xp.CODE == 'bch15':
        mats_s['4 checks (standard H)'] = struct(H0); alphas.setdefault('4 checks (standard H)', tune(struct(H0))[0])
        ref = '4 checks (standard H)'
    decs = {k: (lambda S, a: (lambda l: nms(l, S, a)))(S, alphas[k]) for k, S in mats_s.items()}
    if xp.CODE == 'bch15':
        decs['ML'] = lambda l: C.ml_decode(l)
    res = xp.evaluate(decs, snrs, ref=ref, min_fe=500, ckpt=xp.CK('exp5_eval'))
    out = {k: {'db': xp.db_at(v), 'checks': mats_s[k]['M'] if k in mats_s else None,
               'edges': mats_s[k]['E'] if k in mats_s else None, 'alpha': alphas.get(k), 'points': v}
           for k, v in res.items()}
    json.dump(out, open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp5.json'), 'w'), indent=1)
    if xp.CODE == 'bch15':
        json.dump({str(m): k for m, (k, _, _) in sets.items()},
                  open(os.path.join(xp.HERE, 'res', 'bch15_exp5_sets.json'), 'w'))
    print('done', {k: (v['db'], v['edges']) for k, v in out.items()}, round(time.time() - t0), file=log, flush=True)
