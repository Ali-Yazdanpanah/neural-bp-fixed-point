"""Shared machinery for the overnight hardware experiments.
Builds on core.py (codes, channel, normalized min-sum) and exact.py (the paper's weight structure).
Conventions: l = ln P(0)/P(1); 6-bit messages with 1 fractional bit unless stated; all-zero training."""
import os, sys, json, time, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch
import core as C
import exact as X

torch.set_num_threads(int(os.environ.get('NT', '1')))
ITERS = X.ITERS
CODE = C.CODE
HERE = os.path.dirname(os.path.abspath(__file__))
CK = lambda tag: os.path.join(HERE, 'ck', f'{C.CODE}_{tag}')
os.makedirs(os.path.join(HERE, 'ck'), exist_ok=True)
DEG = torch.tensor(C.H.sum(0))                      # bit-node degrees
DEG_VALUES = sorted(set(DEG.tolist()))
DEG_CLS = torch.tensor([DEG_VALUES.index(d) for d in DEG.tolist()])   # class index per bit
TARGET = 1e-4 if CODE == 'bch15' else 1e-3          # BER where dB is read off

# ---------------------------------------------------------------- weight parameterisations
PARAMS = {  # name -> shape of the free parameters
    'g1': lambda: {'a': torch.ones(1)},
    'it': lambda: {'a': torch.ones(ITERS)},
    'deg': lambda: {'a': torch.ones(ITERS, len(DEG_VALUES))},
    'edge': lambda: {'a': torch.ones(ITERS, C.E)},
    'full': lambda: {k: v.clone() for k, v in X.init_w().items()},
}


def n_params(name):
    return sum(v.numel() for v in PARAMS[name]().values())


def build_W(name, p, proj=None):
    """Map free parameters to the paper's full weight set (ch, pair, och, out), so every variant runs
    through the same decoder (exact.decode_x) and the same fixed-point model."""
    f = proj if proj is not None else (lambda w: w)
    if name == 'full':
        return {k: f(v) for k, v in p.items()}
    a = f(p['a'])
    ones_n = torch.ones(ITERS, C.N)
    if name == 'g1':
        at = a.expand(ITERS)[:, None]
        pair, out = at.expand(ITERS, X.P), at.expand(ITERS, C.E)
    elif name == 'it':
        pair, out = a[:, None].expand(ITERS, X.P), a[:, None].expand(ITERS, C.E)
    elif name == 'deg':
        cls_e = DEG_CLS[C.E_V]                      # class of the bit each edge ends at
        pair, out = a[:, cls_e[X.P_OUT]], a[:, cls_e]
    elif name == 'edge':                            # a weight on each check->bit message, per iteration
        pair, out = a[:, X.P_IN], a
    return {'ch': ones_n, 'pair': pair, 'och': ones_n, 'out': out}


# ---------------------------------------------------------------- straight-through quantisation
_q0, _qw0 = C.quant, X.qw


def _quant_ste(x, bits, frac):
    if bits is None:
        return x
    return x + (_q0(x, bits, frac) - x).detach()


def _qw_ste(w, on):
    return w + (_qw0(w, on) - w).detach() if on else w


class STE:
    """Inside this context the fixed-point rounding passes gradients straight through (for QAT)."""
    def __enter__(self):
        C.quant, X.qw = _quant_ste, _qw_ste

    def __exit__(self, *a):
        C.quant, X.qw = _q0, _qw0


def csd_set(max_digits=2):
    """Weights on the 1/16 grid (|w| <= 31/16) whose canonical signed-digit form has <= max_digits
    non-zero digits: each multiply becomes <= max_digits shifts and one add."""
    def naf_weight(v):
        v, n = abs(v), 0
        while v:
            if v & 1:
                n += 1
                v = v - 1 if (v & 3) == 1 else v + 1
            v >>= 1
        return n
    return torch.tensor(sorted(v / 16 for v in range(-31, 32) if naf_weight(v) <= max_digits))


def make_proj(S):
    def proj(w):
        q = S[(w[..., None] - S).abs().argmin(-1)]
        return w + (q - w).detach()
    return proj


# ---------------------------------------------------------------- training
def zero_batch(per_snr=100, snrs=range(1, 7)):
    s = torch.tensor([C.sigma_for(d) for d in snrs]).repeat_interleave(per_snr)[:, None]
    return torch.clamp(2 * (1.0 + s * torch.randn(len(s), C.N)) / s ** 2, -20, 20)


def train(name, steps, qbits=None, qfrac=None, wq=False, lossw=None, proj=None, batch=None,
          init=None, seed=1, lr=1e-3, log=None, ckpt=None):
    torch.manual_seed(seed)
    p = {k: torch.nn.Parameter(v.clone()) for k, v in (init or PARAMS[name]()).items()}
    opt = torch.optim.RMSprop(list(p.values()), lr=lr)
    s0 = 0
    if ckpt and os.path.exists(ckpt):               # resume after an environment restart
        d = torch.load(ckpt)
        with torch.no_grad():
            for k in p:
                p[k].copy_(d['p'][k])
        opt.load_state_dict(d['opt']); s0 = d['step']; torch.set_rng_state(d['rng'])
    lw = torch.tensor(lossw if lossw is not None else [1.0] * ITERS)
    lw = lw / lw.sum()
    t0 = time.time()
    for s in range(s0, steps):
        if ckpt and s % 200 == 0 and s > s0:
            torch.save({'p': {k: v.detach() for k, v in p.items()}, 'opt': opt.state_dict(), 'step': s,
                        'rng': torch.get_rng_state()}, ckpt + '.tmp')
            os.replace(ckpt + '.tmp', ckpt)
        l = batch() if batch else zero_batch()
        W = build_W(name, p, proj)
        if qbits:
            with STE():
                outs = X.decode_x(l, 'ms', W, qbits=qbits, qfrac=qfrac, wq=wq, ret_all=True)
        else:
            outs = X.decode_x(l, 'ms', W, ret_all=True)
        loss = sum(w * torch.nn.functional.softplus(-torch.clamp(o, -30, 30)).mean() for w, o in zip(lw, outs))
        opt.zero_grad(); loss.backward(); opt.step()
        if log and s % 500 == 0:
            print(name, s, round(loss.item(), 5), round(time.time() - t0), file=log, flush=True)
    return {k: v.detach().clone() for k, v in p.items()}


def save_p(p, path):
    json.dump({k: v.tolist() for k, v in p.items()}, open(path, 'w'))


def load_p(path):
    """Saved parameters are the latent (pre-projection) values; CSD-trained files are projected here
    onto their weight set so every consumer sees the weights the decoder actually used."""
    p = {k: torch.tensor(v) for k, v in json.load(open(path)).items()}
    for tag, S in (('_csd2', 2), ('_csd1', 1)):
        if path.endswith(tag + '.json'):
            pr = make_proj(csd_set(S))
            p = {k: pr(v).detach() for k, v in p.items()}
    return p


# ---------------------------------------------------------------- evaluation
def evaluate(decs, snrs, ref=None, min_fe=500, maxf=None, B=None, seed=7, ckpt=None):
    """Paired Monte Carlo: identical codewords and noise for every decoder. Returns BER/FER per SNR and
    McNemar z of each decoder against `ref` (z > 2: decoder has fewer frame errors than ref)."""
    B = B or (50000 if CODE == 'bch15' else 20000)
    maxf = maxf or (4_000_000 if CODE == 'bch15' else 1_000_000)
    torch.manual_seed(seed)
    res = {k: {} for k in decs}
    cp = json.load(open(ckpt)) if ckpt and os.path.exists(ckpt) else {'res': {}, 'cur': None}
    for k in decs:
        res[k].update({float(s): v for s, v in cp['res'].get(k, {}).items()})
    for snr in snrs:
        if all(snr in res[k] for k in decs):
            continue
        st = {k: [0, 0] for k in decs}; only = {k: [0, 0] for k in decs}; n = 0
        if cp['cur'] and cp['cur']['snr'] == snr:
            st, only, n = cp['cur']['st'], cp['cur']['only'], cp['cur']['n']
            torch.manual_seed(seed + int(n))
        while n < maxf:
            cw = C.random_codewords(B); l = C.channel(cw, snr)
            fe = {}
            for k, f in decs.items():
                with torch.no_grad():
                    out = f(l)
                hard = out if k == 'ML' else (out < 0).float()
                err = hard != cw
                st[k][0] += int(err.sum()); fe[k] = err.any(1); st[k][1] += int(fe[k].sum())
            if ref:
                for k in decs:
                    only[k][0] += int((fe[k] & ~fe[ref]).sum()); only[k][1] += int((fe[ref] & ~fe[k]).sum())
            n += B
            if ckpt:
                torch.manual_seed(seed + int(n))
                cp['cur'] = {'snr': snr, 'st': st, 'only': only, 'n': n}
                json.dump(cp, open(ckpt + '.tmp', 'w')); os.replace(ckpt + '.tmp', ckpt)
            if min(v[1] for v in st.values()) >= min_fe:
                break
        for k in decs:
            a, b = only[k]
            res[k][snr] = {'ber': st[k][0] / (n * C.N), 'fer': st[k][1] / n, 'fe': st[k][1], 'frames': n,
                           'z_vs_ref': round((b - a) / max(1, a + b) ** 0.5, 2) if ref and k != ref else None}
        if ckpt:
            cp = {'res': {k: {str(s): v for s, v in res[k].items()} for k in decs}, 'cur': None}
            json.dump(cp, open(ckpt + '.tmp', 'w')); os.replace(ckpt + '.tmp', ckpt)
    return res


def db_at(res_k, target=TARGET):
    """Eb/N0 where BER crosses target, by linear interpolation of log10(BER) between grid points."""
    xs = sorted(res_k)
    ys = [math.log10(max(res_k[x]['ber'], 1e-12)) for x in xs]
    t = math.log10(target)
    for i in range(len(xs) - 1):
        if (ys[i] - t) * (ys[i + 1] - t) <= 0 and ys[i] != ys[i + 1]:
            return round(xs[i] + (t - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i]), 3)
    return None


def dec_W(W, qbits=6, qfrac=1, wq=True):
    return lambda l: X.decode_x(l, 'ms', W, qbits=qbits, qfrac=qfrac, wq=wq)


def dec_nms(alpha, qbits=6, qfrac=1):
    return lambda l: C.decode(l, 'ms', alpha=alpha, qbits=qbits, qfrac=qfrac, wq=4 if qbits else None)
