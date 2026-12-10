"""Train neural normalized min-sum weights the paper's way: all-zero codeword only,
Eb/N0 drawn from 1..6 dB, loss after every iteration (multiloss), RMSProp lr 1e-3."""
import sys, json, time
import torch
import core as C

mode = sys.argv[1]            # 'shared' (E weights) or 'periter' (iters x E weights)
kind = sys.argv[3] if len(sys.argv) > 3 else 'ms'
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
iters = 5
torch.manual_seed(0)
shape = (C.E,) if mode == 'shared' else (iters, C.E)
w = torch.nn.Parameter(torch.full(shape, 0.8))
opt = torch.optim.RMSprop([w], lr=1e-3)
snrs = torch.arange(1, 7).float()
per = 100                     # frames per SNR point per batch (paper: 20)
t0 = time.time()
for s in range(steps):
    sig = torch.sqrt(1.0 / (2 * C.R * 10 ** (snrs / 10))).repeat_interleave(per)[:, None]
    y = 1.0 + sig * torch.randn(len(sig), C.N)          # all-zero codeword -> all +1
    l = torch.clamp(2 * y / sig ** 2, -20, 20)
    outs = C.decode(l, kind, iters=iters, w=w, ret_all=True)
    loss = sum(torch.nn.functional.softplus(-torch.clamp(o, -30, 30)).mean() for o in outs) / iters
    opt.zero_grad(); loss.backward(); opt.step()
    if s % 500 == 0:
        print(s, round(loss.item(), 5), round(time.time() - t0, 1), flush=True)
json.dump(w.detach().tolist(), open(f'w_{mode}_{C.CODE}' + ('' if kind == 'ms' else '_' + kind) + '.json', 'w'))
print('done', w.detach().min().item(), w.detach().max().item(), w.detach().mean().item())
