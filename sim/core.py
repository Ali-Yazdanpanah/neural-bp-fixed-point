"""BCH(15,11) decoders: BP, min-sum, normalized min-sum, neural normalized min-sum,
in floating point and fixed point. LLR convention: l = ln P(0)/P(1), positive means bit 0."""
import os
import numpy as np
import torch

torch.set_num_threads(2)
CODE = os.environ.get('CODE', 'bch15')
N, K = (15, 11) if CODE == 'bch15' else (63, 45)
R = K / N


def bch15_H():
    # columns are alpha^i in GF(16) with primitive polynomial x^4 + x + 1
    a, cols = 1, []
    for _ in range(N):
        cols.append([(a >> b) & 1 for b in range(4)])
        a <<= 1
        if a & 0x10:
            a ^= 0x13
    return np.array(cols, dtype=np.int64).T  # 4 x 15


if CODE == 'bch15':
    H = bch15_H()
else:
    import bch63
    H, G63 = bch63.build()
M = H.shape[0]
EDGES = [(c, v) for c in range(M) for v in range(N) if H[c, v]]
E = len(EDGES)
E_C = torch.tensor([c for c, _ in EDGES])
E_V = torch.tensor([v for _, v in EDGES])
DC = int(H.sum(1)[0])  # check degree (regular: 8)
assert all(H.sum(1) == DC)
CHECK_IDX = torch.arange(E).view(M, DC)  # edges are grouped by check
V2E = torch.zeros(N, E)
V2E[E_V, torch.arange(E)] = 1.0  # bit-node incidence for sums


def generator():
    # systematic-free: null space of H over GF(2) by brute force on 2^15 words
    words = ((np.arange(2 ** N)[:, None] >> np.arange(N)) & 1)
    cw = words[(words @ H.T % 2).sum(1) == 0]
    assert len(cw) == 2 ** K
    return cw


if CODE == 'bch15':
    CODEWORDS = torch.tensor(generator(), dtype=torch.float32)  # 2048 x 15
    def random_codewords(n):
        return CODEWORDS[torch.randint(0, 2 ** K, (n,))]
else:
    CODEWORDS = None
    G_M = torch.tensor(G63, dtype=torch.float32)
    def random_codewords(n):
        return (torch.randint(0, 2, (n, K)).float() @ G_M) % 2
H_T = torch.tensor(H.T, dtype=torch.float32)


def sigma_for(ebn0_db):
    return float(np.sqrt(1.0 / (2 * R * 10 ** (ebn0_db / 10))))


def channel(cw, ebn0_db, gen=None):
    s = sigma_for(ebn0_db)
    x = 1.0 - 2.0 * cw
    y = x + s * torch.randn(cw.shape, generator=gen)
    return 2.0 * y / s ** 2


def quant(x, bits, frac):
    if bits is None:
        return x
    # round half away from zero (symmetric, like the RTL), saturate to +-(2^(bits-1) - 1)
    m = 2 ** (bits - 1) - 1
    y = x * 2 ** frac
    return torch.clamp(torch.sign(y) * torch.floor(y.abs() + 0.5), -m, m) / 2 ** frac


def syndrome_ok(hard):
    return ((hard @ H_T) % 2).sum(1) == 0


def decode(l, kind, iters=5, w=None, alpha=1.0, qbits=None, qfrac=None, wq=None, ret_all=False):
    """kind: 'bp' | 'ms'. Weights w multiply check->bit messages: scalar alpha (NMS),
    shape (E,) shared over iterations, or (iters, E) per iteration. Returns final LLRs,
    with early termination: a frame keeps its first decision that satisfies every check."""
    B = l.shape[0]
    lq = quant(torch.clamp(l, -1e3, 1e3), qbits, qfrac)
    cv = torch.zeros(B, E)
    outs = []
    final = None
    done = torch.zeros(B, dtype=torch.bool)
    for t in range(iters):
        if w is None:
            wt = torch.full((E,), float(alpha))
        else:
            wt = w[t] if w.dim() == 2 else w
        if wq is not None:
            wt = torch.clamp(torch.round(wt * 2 ** wq), 0, 2 ** (wq + 1) - 1) / 2 ** wq
        wcv = cv * wt
        if qbits is not None and (w is not None or alpha != 1.0):
            wcv = quant(wcv, qbits, qfrac)
        tot = lq + wcv @ V2E.T                       # B x N
        if qbits is not None:                         # bit-node accumulator: +4 integer bits (dv <= 11), lossless
            tot = quant(tot, qbits + 4, qfrac)
        vc = tot[:, E_V] - wcv                        # extrinsic: leave the receiver out
        vc = quant(vc, qbits, qfrac)
        g = vc[:, CHECK_IDX]                          # B x M x DC
        if kind == 'bp':
            tg = torch.tanh(torch.clamp(g, -30, 30) / 2)
            tg = torch.where(tg.abs() < 1e-12, torch.full_like(tg, 1e-12), tg)
            prod = tg.prod(-1, keepdim=True)
            ratio = torch.clamp(prod / tg, -1 + 1e-7, 1 - 1e-7)
            cvn = 2 * torch.atanh(ratio)
        else:
            sg = torch.where(g >= 0, 1.0, -1.0)
            sprod = sg.prod(-1, keepdim=True) * sg
            a = g.abs()
            m1, i1 = a.min(-1, keepdim=True)
            a2 = a.scatter(-1, i1, float('inf'))
            m2 = a2.min(-1, keepdim=True).values
            mag = torch.where(torch.arange(DC) == i1, m2, m1)
            cvn = sprod * mag
        cv = cvn.reshape(B, E)
        wo = wt if w is not None else torch.full((E,), float(alpha))
        if wq is not None:
            wo = torch.clamp(torch.round(wo * 2 ** wq), 0, 2 ** (wq + 1) - 1) / 2 ** wq
        if qbits is not None:                         # output: same scaled messages, same accumulator width
            o = quant(lq + quant(cv * wo, qbits, qfrac) @ V2E.T, qbits + 4, qfrac)
        else:
            o = lq + (cv * wo) @ V2E.T
        outs.append(o)
        if not ret_all:
            hard = (o < 0).float()
            ok = syndrome_ok(hard) & ~done
            if final is None:
                final = o.clone()
            final = torch.where((~done)[:, None], o, final)
            done = done | ok
    return outs if ret_all else final


def ml_decode(l):
    # maximum-likelihood for BPSK/AWGN: codeword with the largest correlation with the LLRs
    corr = l @ (1.0 - 2.0 * CODEWORDS).T
    return CODEWORDS[corr.argmax(1)]
