"""Experiment 6: training on uncorrected frames ("boosting"), the software proxy for error-floor work.
Collect all-zero frames that the 6-bit decoder still fails at high SNR, then fine-tune with half of each batch
drawn from that pool (the other half the normal 1-6 dB batch). Compare frame error rate at high SNR, paired.
A true error floor (FER < 1e-7) needs FPGA emulation; this only shows whether the training signal moves.
Usage: CODE=... python exp6.py -> res/<code>_exp6.json"""
import os, json, time, torch
import xp

C, X = xp.C, xp.X
log = open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp6.log'), 'a')
t0 = time.time()
HI = [6.5, 7.0, 7.5] if xp.CODE == 'bch15' else [6.0, 6.5, 7.0]
COLLECT = 7.0 if xp.CODE == 'bch15' else 6.5
results = {}
for name in ['it', 'full']:
    if name == 'full':
        os.chdir(os.path.join(xp.HERE, '..')); p0 = X.load('ms'); os.chdir(xp.HERE)
    else:
        p0 = xp.load_p(os.path.join(xp.HERE, 'res', f'{xp.CODE}_it.json'))
    W0 = xp.build_W(name, p0)
    # collect failures of the current decoder on all-zero frames
    pool, seen = [], 0
    torch.manual_seed(21)
    while sum(len(x) for x in pool) < 1500 and seen < 20_000_000:
        l = xp.zero_batch(per_snr=20000 if xp.CODE == 'bch15' else 5000, snrs=[COLLECT])
        with torch.no_grad():
            o = X.decode_x(l, 'ms', W0, qbits=6, qfrac=1, wq=True)
        bad = (o < 0).any(1)
        pool.append(l[bad]); seen += len(l)
    pool = torch.cat(pool)
    print(name, 'pool', len(pool), 'from', seen, round(time.time() - t0), file=log, flush=True)

    def batch():
        idx = torch.randint(0, len(pool), (300,))
        return torch.cat([pool[idx], xp.zero_batch(per_snr=50)])

    steps = 2000 if xp.CODE == 'bch15' else 1000
    pb = xp.train(name, steps, batch=batch, init=p0, lr=3e-4, log=log, ckpt=xp.CK(f'exp6_train_{name}'))
    xp.save_p(pb, os.path.join(xp.HERE, 'res', f'{xp.CODE}_{name}_boost.json'))
    Wb = xp.build_W(name, pb)
    res = xp.evaluate({'original': xp.dec_W(W0), 'boosted': xp.dec_W(Wb)}, HI, ref='original', min_fe=300,
                      maxf=30_000_000 if xp.CODE == 'bch15' else 3_000_000, ckpt=xp.CK(f'exp6_hi_{name}'))
    lowres = xp.evaluate({'original': xp.dec_W(W0), 'boosted': xp.dec_W(Wb)}, [5.0], ref='original', min_fe=500, ckpt=xp.CK(f'exp6_lo_{name}'))
    results[name] = {'pool': len(pool), 'collected_from': seen, 'high_snr': res, 'at_5dB': lowres}
    print(name, json.dumps(results[name]), round(time.time() - t0), file=log, flush=True)
    json.dump(results, open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp6.partial.json'), 'w'), indent=1)
print('done', round(time.time() - t0), file=log, flush=True)
os.replace(os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp6.partial.json'), os.path.join(xp.HERE, 'res', f'{xp.CODE}_exp6.json'))
