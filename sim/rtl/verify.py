"""Bit-exact check of the generated RTL against the PyTorch fixed-point models.
Each RTL module is compiled to C++ with Yosys CXXRTL and chained for 5 iterations (cvn fed back as cv);
every iteration's output LLRs o must equal core.decode / exact.decode_x (ret_all) exactly.
Usage: python verify.py [frames]"""
import os, sys, json, subprocess, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ.setdefault('CODE', 'bch15')
import core as C, exact as X
D = os.path.dirname(os.path.abspath(__file__))
INC = subprocess.run(['python3', '-c', 'import yowasp_yosys,os;print(os.path.dirname(yowasp_yosys.__file__))'],
                     capture_output=True, text=True).stdout.strip() + '/share/include/backends/cxxrtl/runtime'
N, E, P = C.N, C.E, X.P


_built = {}


def build(mod, ins, outs):
    exe = os.path.join(D, 'build', mod)
    if mod in _built:
        return exe
    _built[mod] = 1
    os.makedirs(os.path.dirname(exe), exist_ok=True)
    subprocess.run(['yowasp-yosys', '-q', '-p', f'read_verilog -sv {mod}.v; hierarchy -top {mod}; proc; opt; '
                    f'write_cxxrtl {exe}.cc'], cwd=D, check=True)
    cxx = ['#include "%s.cc"' % exe, '#include <iostream>', '#include <string>', 'int main(){',
           f'  cxxrtl_design::p_{mod.replace("_", "__")} top; std::string h;', '  while (std::cin >> h) {']
    for i, (nm, w) in enumerate(ins):
        if i:
            cxx.append('    std::cin >> h;')
        cxx.append(f'    for (size_t k = 0; k < top.p_{nm}__f.chunks; k++) top.p_{nm}__f.data[k] = '
                   f'std::stoul(h.substr(h.size() - 8 * (k + 1), 8), nullptr, 16);')
    cxx.append('    top.step();')
    for nm, w in outs:
        cxx.append(f'    for (size_t k = top.p_{nm}__f.chunks; k-- > 0;) printf("%08x", top.p_{nm}__f.data[k]); printf(" ");')
    cxx += ['    printf("\\n");', '  }', '}']
    open(exe + '_tb.cc', 'w').write('\n'.join(cxx))
    subprocess.run(['g++', '-O1', '-std=c++14', f'-I{INC}', exe + '_tb.cc', '-o', exe], check=True)
    return exe


def pack(vals, w):
    """list of signed ints (B x n) -> hex strings, element 0 in the low bits, padded to 32-bit chunks."""
    out = []
    for row in vals:
        x = 0
        for i, v in enumerate(row):
            x |= (int(v) & ((1 << w) - 1)) << (i * w)
        nb = len(row) * w
        out.append(format(x, 'x').zfill(((nb + 31) // 32) * 8))
    return out


def unpack(hexs, n, w):
    res = []
    for h in hexs:
        x = int(h, 16)
        row = []
        for i in range(n):
            v = (x >> (i * w)) & ((1 << w) - 1)
            row.append(v - (1 << w) if v >> (w - 1) else v)
        res.append(row)
    return torch.tensor(res)


def run(exe, ports):
    """ports: list of (rows of ints, width); returns list of output hex strings per line."""
    cols = [pack(r, w) for r, w in ports]
    inp = '\n'.join(' '.join(c[i] for c in cols) for i in range(len(cols[0]))) + '\n'
    o = subprocess.run([exe], input=inp, capture_output=True, text=True, check=True).stdout.split('\n')
    return [ln.split() for ln in o if ln.strip()]


def main(frames):
    torch.manual_seed(5)
    cfg = json.load(open(os.path.join(D, '..', 'cfg_bch15.json')))
    qb, qf = cfg['qbits'], cfg['qfrac']
    Wm = {k: torch.tensor(v) for k, v in json.load(open(os.path.join(D, '..', 'wx_bch15_ms.json'))).items()}
    report = {}
    for snr in [2.0, 4.0, 6.0]:   # low SNR exercises saturation and sign flips
        cw = C.random_codewords(frames); l = C.channel(cw, snr)
        li = (C.quant(torch.clamp(l, -1e3, 1e3), qb, qf) * 2 ** qf).round().int().tolist()
        # normalized min-sum, alpha hard-wired
        ref = C.decode(l, 'ms', alpha=cfg['alpha'], qbits=qb, qfrac=qf, wq=4, ret_all=True)
        exe = build('nms_const', [('l', 6), ('cv', 6)], [('cvn', 6), ('o', 10)])
        cv = [[0] * E for _ in range(frames)]; bad = 0
        for t in range(5):
            out = run(exe, [(li, 6), (cv, 6)])
            cv = unpack([o[0] for o in out], E, 6).tolist()
            o = unpack([o[1] for o in out], N, 10)
            bad += int((o != (ref[t] * 2 ** qf).round().int()).any(1).sum())
        report[f'nms_const@{snr}'] = bad
        exp = build('nms_prog', [('l', 6), ('cv', 6), ('alpha', 6)], [('cvn', 6), ('o', 10)])
        cv = [[0] * E for _ in range(frames)]; bad = 0
        for t in range(5):
            out = run(exp, [(li, 6), (cv, 6), ([[11]] * frames, 6)])
            cv = unpack([o[0] for o in out], E, 6).tolist()
            o = unpack([o[1] for o in out], N, 10)
            bad += int((o != (ref[t] * 2 ** qf).round().int()).any(1).sum())
        report[f'nms_prog@{snr}'] = bad
        # neural min-sum with per-iteration weights as inputs
        ref = X.decode_x(l, 'ms', Wm, qbits=qb, qfrac=qf, wq=True, ret_all=True)
        exe = build('neural_prog', [('l', 6), ('cv', 6), ('wch', 6), ('wp', 6), ('woc', 6), ('wo', 6)],
                    [('cvn', 6), ('o', 14)])
        cv = [[0] * E for _ in range(frames)]; bad = 0
        for t in range(5):
            wi = {k: (X.qw(Wm[k][t], True) * 16).round().int().tolist() for k in ['ch', 'pair', 'och', 'out']}
            rep = lambda v: [v] * frames
            cv_in = cv
            out = run(exe, [(li, 6), (cv, 6), (rep(wi['ch']), 6), (rep(wi['pair']), 6), (rep(wi['och']), 6),
                            (rep(wi['out']), 6)])
            cv = unpack([o[0] for o in out], E, 6).tolist()
            o = unpack([o[1] for o in out], N, 14)
            bad += int((o != (ref[t] * 2 ** (qf + 2)).round().int()).any(1).sum())
            if t == X_T:   # the hard-wired variant must match the programmable one at its iteration
                exc = build('neural_const', [('l', 6), ('cv', 6)], [('cvn', 6), ('o', 14)])
                outc = run(exc, [(li, 6), (cv_in, 6)])
                report[f'neural_const_vs_prog@{snr}'] = sum(a != b for a, b in zip(outc, out))
        report[f'neural_prog@{snr}'] = bad
    print(json.dumps({'frames_per_snr': frames, 'iterations': 5, 'frames_with_any_mismatch': report}))


X_T = 1
if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
