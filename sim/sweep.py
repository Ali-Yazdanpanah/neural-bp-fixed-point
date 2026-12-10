"""Bit-width sweep at a fixed Eb/N0: BER of normalized min-sum and neural min-sum (paper weights)
for 4..8-bit messages. For each width, the fractional-bit split is chosen per decoder (best of 0..3)
on a separate selection set (100k frames, own seed), then BER is reported on a fresh 400k-frame test set."""
import json, torch, core as C, exact as X
cfg = json.load(open('cfg_bch63.json')); a = cfg['alpha']
Wm = X.load('ms'); Wb = X.load('bp')
SNR, NF, NSEL, B = 6.0, 400_000, 100_000, 20000
def make(seed, n):
    torch.manual_seed(seed); out = []
    for _ in range(n // B):
        cw = C.random_codewords(B); out.append((cw, C.channel(cw, SNR)))
    return out
TEST, SEL = make(11, NF), make(12, NSEL)
def ber(f, data=TEST):
    e = 0
    for cw, l in data:
        e += int(((f(l) < 0).float() != cw).sum())
    return e / (len(data) * B * C.N)
res = {'snr': SNR, 'frames': NF, 'selection_frames': NSEL,
       'float': {'BP': ber(lambda l: C.decode(l, 'bp')),
                 'Neural BP, paper weights': ber(lambda l: X.decode_x(l, 'bp', Wb)),
                 'Normalized MS': ber(lambda l: C.decode(l, 'ms', alpha=a)),
                 'Neural MS, paper weights': ber(lambda l: X.decode_x(l, 'ms', Wm))},
       'fixed': {'Normalized MS': {}, 'Neural MS, paper weights': {}}}
print(res['float'], flush=True)
for b in [4, 5, 6, 7, 8]:
    for name, f in [('Normalized MS', lambda l, b, q: C.decode(l, 'ms', alpha=a, qbits=b, qfrac=q, wq=4)),
                    ('Neural MS, paper weights', lambda l, b, q: X.decode_x(l, 'ms', Wm, qbits=b, qfrac=q, wq=True))]:
        sel = min(((ber(lambda l: f(l, b, q), SEL), q) for q in range(0, 4)))   # choose on held-out set
        q = sel[1]; best = (ber(lambda l: f(l, b, q)), q)                       # report on test set
        res['fixed'][name][b] = {'ber': best[0], 'frac': best[1], 'sel_ber': sel[0]}
        print(b, name, best, flush=True)
    json.dump(res, open('sweep_bch63.json', 'w'), indent=1)
