"""Bit-exact check of the gen2.py variants against exact.decode_x at 6 bits, 5 chained iterations
(the iteration index t, or that iteration's weight codes, is fed to the RTL each iteration).
Usage: python verify2.py FRAMES variant..."""
import os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('CODE', 'bch15')
import verify as V
import gen2
from gen2 import xp, N, E, PAIRS, q16, csd_code
X, C = xp.X, xp.C
D = gen2.D


def weights(variant):
    if variant.startswith('sc_'):
        return gen2.full_W(variant[3:])
    if variant == 'neural_mux':
        return {k: torch.tensor(v) for k, v in json.load(open(os.path.join(D, '..', 'wx_bch15_ms.json'))).items()}
    if variant == 'neural_csd':
        return xp.load_p(os.path.join(D, '..', 'xp', 'res', 'bch15_full_csd2.json'))


def check(variant, frames):
    torch.manual_seed(11)
    W = weights(variant)
    rep = {}
    for snr in [2.0, 4.0, 6.0]:
        cw = C.random_codewords(frames); l = C.channel(cw, snr)
        li = (C.quant(torch.clamp(l, -1e3, 1e3), 6, 1) * 2).round().int().tolist()
        with torch.no_grad():
            ref = X.decode_x(l, 'ms', W, qbits=6, qfrac=1, wq=True, ret_all=True)
        if variant == 'neural_csd':
            exe = V.build(variant, [('l', 6), ('cv', 6), ('wch', 10), ('wp', 10), ('woc', 10), ('wo', 10)],
                          [('cvn', 6), ('o', 14)])
        else:
            exe = V.build(variant, [('l', 6), ('cv', 6), ('t', 3)], [('cvn', 6), ('o', 14)])
        cv = [[0] * E for _ in range(frames)]; bad = 0
        for t in range(5):
            if variant == 'neural_csd':
                code = lambda k, n: [[csd_code(q16(float(W[k][t][i]))) for i in range(n)]] * frames
                ports = [(li, 6), (cv, 6), (code('ch', N), 10), (code('pair', len(PAIRS)), 10),
                         (code('och', N), 10), (code('out', E), 10)]
            else:
                ports = [(li, 6), (cv, 6), ([[t]] * frames, 3)]
            out = V.run(exe, ports)
            cv = V.unpack([o[0] for o in out], E, 6).tolist()
            o = V.unpack([o[1] for o in out], N, 14)
            bad += int((o != (ref[t] * 8).round().int()).any(1).sum())
        rep[snr] = bad
    return rep


if __name__ == '__main__':
    fr = int(sys.argv[1])
    res = {}
    for v in sys.argv[2:]:
        res[v] = check(v, fr)
        print(v, res[v], flush=True)
    path = os.path.join(D, 'verify2.json')
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update({v: {'frames_per_snr': fr, 'iterations': 5, 'frames_with_mismatch': r} for v, r in res.items()})
    json.dump(old, open(path, 'w'), indent=1)
