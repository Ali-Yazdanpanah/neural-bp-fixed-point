"""Train every variant needed by experiments 1, 2, 4 and 7 for one code (CODE env).
Outputs res/<code>_<variant>.json; log in res/<code>_train.log."""
import os, json, torch
import xp

C, X = xp.C, xp.X
os.makedirs(os.path.join(xp.HERE, 'res'), exist_ok=True)
R = lambda n: os.path.join(xp.HERE, 'res', f'{xp.CODE}_{n}.json')
log = open(os.path.join(xp.HERE, 'res', f'{xp.CODE}_train.log'), 'a')
S = int(os.environ.get('STEPS', '3000'))
os.chdir(os.path.join(xp.HERE, '..')); full0 = X.load('ms'); os.chdir(xp.HERE)
cfg = json.load(open(os.path.join(xp.HERE, '..', f'cfg_{xp.CODE}.json')))
QF4 = 0                                               # 4-bit split chosen by the held-out sweep (frac 0)


def job(name, fn):
    if os.path.exists(R(name)):
        return xp.load_p(R(name))
    global CUR
    CUR = xp.CK('train_' + name)
    p = fn()
    xp.save_p(p, R(name))
    print('done', name, flush=True, file=log)
    return p


# Experiment 2: parameterisation ladder (float training, evaluated at 6 bits)
job('g1', lambda: xp.train('g1', S // 3, log=log, ckpt=CUR))
CUR = None
p_it = job('it', lambda: xp.train('it', S, log=log, ckpt=CUR))
job('deg', lambda: xp.train('deg', S, log=log, ckpt=CUR))
job('edge', lambda: xp.train('edge', S, log=log, ckpt=CUR))
# Experiment 1: paper structure with shift-and-add (<= 2 CSD digits) weights, fine-tuned from float
job('full_csd2', lambda: xp.train('full', S, proj=xp.make_proj(xp.csd_set(2)), init=full0, log=log, ckpt=CUR))
job('full_csd1', lambda: xp.train('full', S, proj=xp.make_proj(xp.csd_set(1)), init=full0, log=log, ckpt=CUR))
# Experiment 4: quantisation-aware training at 4 bits (fine-tuned from the float weights)
job('full_qat4', lambda: xp.train('full', S, qbits=4, qfrac=QF4, wq=True, init=full0, log=log, ckpt=CUR))
job('it_qat4', lambda: xp.train('it', S, qbits=4, qfrac=QF4, wq=True, init=p_it, log=log, ckpt=CUR))
job('full_qat6', lambda: xp.train('full', S, qbits=6, qfrac=1, wq=True, init=full0, log=log, ckpt=CUR))
# Experiment 7: loss weighting over iterations (per-iteration alpha)
job('it_front', lambda: xp.train('it', S, lossw=[16, 8, 4, 2, 1], log=log, ckpt=CUR))
job('it_last', lambda: xp.train('it', S, lossw=[0, 0, 0, 0, 1], log=log, ckpt=CUR))
print('ALL DONE', flush=True, file=log)
