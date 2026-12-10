"""Monte-Carlo BER/FER of every decoder on random codewords (not just all-zero)."""
import json, sys, time
import numpy as np
import torch
import core as C

torch.manual_seed(123)
w_sh = torch.tensor(json.load(open(f'w_shared_{C.CODE}.json')))
w_pi = torch.tensor(json.load(open(f'w_periter_{C.CODE}.json')))
cfg = json.load(open(f'cfg_{C.CODE}.json'))            # alpha (best NMS), qbits, qfrac, wq
a, qb, qf, wq = cfg['alpha'], cfg['qbits'], cfg['qfrac'], cfg['wq']

DEC = ({'ML': lambda l: C.ml_decode(l)} if C.CODE == 'bch15' else {})
w_bp = torch.tensor(json.load(open(f'w_periter_{C.CODE}_bp.json')))
ab = cfg['bp_alpha']
DEC.update({
    'BP': lambda l: C.decode(l, 'bp'),
    'Neural BP, per-iteration w (paper)': lambda l: C.decode(l, 'bp', w=w_bp),
    'BP, one scaling factor': lambda l: C.decode(l, 'bp', alpha=ab),
    'Min-sum': lambda l: C.decode(l, 'ms'),
    'Normalized MS, one factor': lambda l: C.decode(l, 'ms', alpha=a),
    'Neural MS, shared w': lambda l: C.decode(l, 'ms', w=w_sh),
    'Neural MS, per-iteration w': lambda l: C.decode(l, 'ms', w=w_pi),
    'Normalized MS, 6-bit': lambda l: C.decode(l, 'ms', alpha=a, qbits=qb, qfrac=qf, wq=wq),
    'Neural MS, shared w, 6-bit': lambda l: C.decode(l, 'ms', w=w_sh, qbits=qb, qfrac=qf, wq=wq),
})
snrs = [float(s) for s in sys.argv[1:]] or [1, 2, 3, 4, 5, 6, 7, 8]
res = {k: {} for k in DEC}
B = 50000 if C.CODE == 'bch15' else 20000
MAXF = 3_000_000 if C.CODE == 'bch15' else 600_000
MINFE = 300
for snr in snrs:
    t0 = time.time()
    stats = {k: [0, 0, 0] for k in DEC}      # bit errors, frame errors, frames
    n = 0
    while n < MAXF:
        cw = C.random_codewords(B)
        l = C.channel(cw, snr)
        for k, f in DEC.items():
            out = f(l)
            hard = out if k == 'ML' else (out < 0).float()
            err = (hard != cw)
            stats[k][0] += int(err.sum()); stats[k][1] += int(err.any(1).sum()); stats[k][2] += B
        n += B
        if min(s[1] for s in stats.values()) >= MINFE:
            break
    for k, (be, fe, nf) in stats.items():
        res[k][snr] = {'ber': be / (nf * C.N), 'fer': fe / nf, 'frames': nf, 'fe': fe}
    print(snr, n, round(time.time() - t0, 1), {k: f"{v[snr]['ber']:.2e}" for k, v in res.items()}, flush=True)
    json.dump(res, open(f'results_{C.CODE}.json', 'w'), indent=1)
