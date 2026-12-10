"""The paper's exact weight structure (Nachmani et al. 2016, eqs. 4-6):
per iteration, a weight on the channel LLR of each bit and on every edge pair (e, e') at a bit;
output layer with a weight on l_v and on every incoming check message.
Usage: python exact.py train bp|ms STEPS      -> wx_<code>_<kind>.json
       python exact.py eval SNR...            -> resx_<code>.json"""
import sys, json, time
import torch
import core as C

ITERS = 5
pairs = [(e, f) for e, (c, v) in enumerate(C.EDGES) for f, (c2, v2) in enumerate(C.EDGES) if v2 == v and c2 != c]
P_OUT = torch.tensor([p[0] for p in pairs])
P_IN = torch.tensor([p[1] for p in pairs])
P = len(pairs)


def qw(w, on):
    # 6-bit signed weights on a 1/16 grid (range about -2..2)
    return torch.clamp(torch.sign(w) * torch.floor((w * 16).abs() + 0.5), -31, 31) / 16 if on else w


def decode_x(l, kind, W, qbits=None, qfrac=None, wq=False, ret_all=False):
    B = l.shape[0]
    lq = C.quant(torch.clamp(l, -1e3, 1e3), qbits, qfrac)
    cv = torch.zeros(B, C.E)
    outs, final, done = [], None, torch.zeros(B, dtype=torch.bool)
    for t in range(ITERS):
        wch, wp = qw(W['ch'][t], wq), qw(W['pair'][t], wq)
        contrib = C.quant(cv[:, P_IN] * wp, qbits + 4, qfrac + 2) if qbits else cv[:, P_IN] * wp
        base = C.quant((wch * lq)[:, C.E_V], qbits + 4, qfrac + 2) if qbits else (wch * lq)[:, C.E_V]
        vc = base.index_add(1, P_OUT, contrib)
        if qbits:                                     # accumulator: products at (b+4, f+2), +4 bits for <= 12 terms
            vc = C.quant(vc, qbits + 8, qfrac + 2)
        vc = C.quant(vc, qbits, qfrac) if qbits else torch.clamp(vc, -20, 20)
        g = vc[:, C.CHECK_IDX]
        if kind == 'bp':
            tg = torch.tanh(torch.clamp(g, -20, 20) / 2)
            tg = torch.where(tg.abs() < 1e-12, torch.full_like(tg, 1e-12), tg)
            ratio = torch.clamp(tg.prod(-1, keepdim=True) / tg, -1 + 1e-7, 1 - 1e-7)
            cvn = 2 * torch.atanh(ratio)
        else:
            sg = torch.where(g >= 0, 1.0, -1.0)
            sprod = sg.prod(-1, keepdim=True) * sg
            a = g.abs()
            m1, i1 = a.min(-1, keepdim=True)
            m2 = a.scatter(-1, i1, float('inf')).min(-1, keepdim=True).values
            cvn = sprod * torch.where(torch.arange(C.DC) == i1, m2, m1)
        cv = cvn.reshape(B, C.E)
        woc, wo = qw(W['och'][t], wq), qw(W['out'][t], wq)
        if qbits:                                     # output layer: same product and accumulator widths
            o = C.quant(C.quant(woc * lq, qbits + 4, qfrac + 2)
                        + C.quant(cv * wo, qbits + 4, qfrac + 2) @ C.V2E.T, qbits + 8, qfrac + 2)
        else:
            o = woc * lq + (cv * wo) @ C.V2E.T
        outs.append(o)
        if not ret_all:
            ok = C.syndrome_ok((o < 0).float()) & ~done
            final = o.clone() if final is None else torch.where((~done)[:, None], o, final)
            done = done | ok
    return outs if ret_all else final


def init_w():
    return {'ch': torch.ones(ITERS, C.N), 'pair': torch.ones(ITERS, P),
            'och': torch.ones(ITERS, C.N), 'out': torch.ones(ITERS, C.E)}


def train(kind, steps):
    torch.manual_seed(1)
    W = {k: torch.nn.Parameter(v) for k, v in init_w().items()}   # start at plain BP / min-sum
    opt = torch.optim.RMSprop(list(W.values()), lr=1e-3)
    snrs = torch.arange(1, 7).float()
    t0 = time.time()
    for s in range(steps):
        sig = torch.sqrt(1.0 / (2 * C.R * 10 ** (snrs / 10))).repeat_interleave(100)[:, None]
        l = torch.clamp(2 * (1.0 + sig * torch.randn(len(sig), C.N)) / sig ** 2, -20, 20)
        outs = decode_x(l, kind, W, ret_all=True)
        loss = sum(torch.nn.functional.softplus(-torch.clamp(o, -30, 30)).mean() for o in outs) / ITERS
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 1000 == 0:
            print(s, round(loss.item(), 5), round(time.time() - t0), flush=True)
    out = {k: v.detach().tolist() for k, v in W.items()}
    json.dump(out, open(f'wx_{C.CODE}_{kind}.json', 'w'))
    pw = W['pair'].detach()
    print('params', sum(v.numel() for v in W.values()), 'pair w range', round(pw.min().item(), 2),
          round(pw.max().item(), 2), 'mean', round(pw.mean().item(), 3))


def load(kind):
    return {k: torch.tensor(v) for k, v in json.load(open(f'wx_{C.CODE}_{kind}.json')).items()}


def evaluate(snrs):
    cfg = json.load(open(f'cfg_{C.CODE}.json'))
    a, ab, qb, qf = cfg['alpha'], cfg['bp_alpha'], cfg['qbits'], cfg['qfrac']
    Wb, Wm = load('bp'), load('ms')
    DEC = {}
    if C.CODE == 'bch15':
        DEC['ML'] = lambda l: C.ml_decode(l)
    DEC.update({
        'BP': lambda l: C.decode(l, 'bp'),
        'Neural BP, paper weights': lambda l: decode_x(l, 'bp', Wb),
        'BP, one scaling factor': lambda l: C.decode(l, 'bp', alpha=ab),
        'Normalized MS, one factor': lambda l: C.decode(l, 'ms', alpha=a),
        'Neural MS, paper weights': lambda l: decode_x(l, 'ms', Wm),
        'Normalized MS, 6-bit': lambda l: C.decode(l, 'ms', alpha=a, qbits=qb, qfrac=qf, wq=4),
        'Neural MS, paper weights, 6-bit': lambda l: decode_x(l, 'ms', Wm, qbits=qb, qfrac=qf, wq=True),
    })
    PAIRS = [('Neural BP, paper weights', 'BP'), ('Neural BP, paper weights', 'BP, one scaling factor'),
             ('Neural MS, paper weights', 'Normalized MS, one factor'),
             ('Neural MS, paper weights, 6-bit', 'Normalized MS, 6-bit'),
             ('Neural MS, paper weights, 6-bit', 'Neural MS, paper weights')]
    res = {'dec': {k: {} for k in DEC}, 'paired': {f'{x} | {y}': {} for x, y in PAIRS}}
    B = 50000 if C.CODE == 'bch15' else 20000
    for snr in snrs:
        t0 = time.time()
        st = {k: [0, 0] for k in DEC}; pr = {p: [0, 0] for p in res['paired']}; n = 0
        maxf = (4_000_000 if C.CODE == 'bch15' else 2_000_000)
        while n < maxf:
            cw = C.random_codewords(B); l = C.channel(cw, snr)   # identical noise for every decoder
            fe = {}
            for k, f in DEC.items():
                out = f(l); hard = out if k == 'ML' else (out < 0).float()
                err = hard != cw; st[k][0] += int(err.sum()); fe[k] = err.any(1); st[k][1] += int(fe[k].sum())
            for x, y in PAIRS:
                pr[f'{x} | {y}'][0] += int((fe[x] & ~fe[y]).sum())   # only x fails
                pr[f'{x} | {y}'][1] += int((fe[y] & ~fe[x]).sum())   # only y fails
            n += B
            if min(v[1] for v in st.values()) >= 1000:
                break
        for k, (be, fr) in st.items():
            res['dec'][k][snr] = {'ber': be / (n * C.N), 'fer': fr / n, 'fe': fr, 'frames': n}
        for p, (x_only, y_only) in pr.items():
            z = (y_only - x_only) / max(1, (x_only + y_only)) ** 0.5   # McNemar: >2 means x is better
            res['paired'][p][snr] = {'only_x_fails': x_only, 'only_y_fails': y_only, 'z': round(z, 2)}
        print(snr, n, round(time.time() - t0), {k: f"{v[snr]['ber']:.2e}" for k, v in res['dec'].items()}, flush=True)
        print('   paired z:', {p: v[snr]['z'] for p, v in res['paired'].items()}, flush=True)
        json.dump(res, open(f'resx_{C.CODE}.json', 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(sys.argv[2], int(sys.argv[3]))
    else:
        evaluate([float(s) for s in sys.argv[2:]])
