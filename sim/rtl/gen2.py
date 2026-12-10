"""Overnight RTL variants for BCH(15,11), one iteration of a FOLDED engine (iteration index t is an input,
so per-iteration weights must be selectable), in the arithmetic of exact.decode_x at 6 bits:
products rounded to 3 fractional bits, exact accumulation, round to 1 fractional bit, saturate to +-31.

  sc_<param>   weights that depend only on the incoming check message (g1 / it / deg / edge, from
               xp/res/bch15_<param>.json): shared-total bit node, 5 hard-wired constants per product
               selected by t (no general multipliers)
  neural_mux   the paper's structure (per edge pair), 5 hard-wired constants per product selected by t
  neural_csd   the paper's structure with programmable weights restricted to 2 signed power-of-two digits
               (each multiply = two shifts and an add), weights loaded as 10-bit codes
Usage: python gen2.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen
from gen import G, top, lit, q16, N, E, EV, EDGES_AT, PAIRS, PAIRS_TO
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'xp'))
os.environ.setdefault('CODE', 'bch15')
import xp
import torch

D = os.path.dirname(os.path.abspath(__file__))
IT = 5


def full_W(param):
    p = xp.load_p(os.path.join(D, '..', 'xp', 'res', f'bch15_{param}.json'))
    return {k: v.detach() for k, v in xp.build_W(param, p).items()}


def sel(g, name, width, x, consts, pw=11, k=2):
    """name = round(x * K_t / 2^k) for the constant K_t picked by the 3-bit iteration index t.
    Each candidate is a constant multiply (shift-and-add after synthesis); a 5-way mux picks one."""
    for j, K in enumerate(consts):
        g.rs(f"{name}_k{j}", width, f"{x} * {lit(K)}", pw, k, None)
    g.w(f"reg signed [{width-1}:0] {name};")
    g.w(f"always @* case (t_0) " + " ".join(f"3'd{j}: {name} = {name}_k{j};" for j in range(len(consts)))
        + f" default: {name} = {name}_k0; endcase")


def sc(param):
    """Weights that depend only on the incoming message (and t): total-minus-own bit node."""
    W = full_W(param)
    w_in = torch.zeros(IT, E)                       # weight applied to check message e when it enters bit v
    for p, (eo, ei) in enumerate(PAIRS):
        w_in[:, ei] = W['pair'][:, p]
    for e in range(E):                              # edges at degree-1 bits have no pairs: weight unused
        if not PAIRS_TO[e] and not any(ei == e for _, ei in PAIRS):
            w_in[:, e] = W['out'][:, e]
    K_in = [[q16(float(w_in[t, e])) for t in range(IT)] for e in range(E)]
    K_out = [[q16(float(W['out'][t, e])) for t in range(IT)] for e in range(E)]
    name = f"sc_{param}"
    tin = [('t', 1, 3)]
    b = G(name + "_bit", [('l', N, 6), ('cv', E, 6)] + tin, [('vc', E, 6)])
    for e in range(E):
        sel(b, f"pr{e}", 9, f"cv_{e}", K_in[e])
    for v in range(N):   # l at 3 fractional bits = l << 2; total <= 4*31 + 4*240 -> 12 bits
        b.wire(f"tot{v}", 12, " + ".join([f"(l_{v} <<< 2)"] + [f"pr{e}" for e in EDGES_AT[v]]))
    for e in range(E):
        b.rs(f"vx{e}", 6, f"tot{EV[e]} - pr{e}", 12, 2, 31)
        b.w(f"assign vc_{e} = vx{e};")
    c = G(name + "_chk", [('l', N, 6), ('vc', E, 6)] + tin, [('cvn', E, 6), ('o', N, 14)])
    c.check_nodes("vc_", "cvn")
    for e in range(E):
        sel(c, f"oc{e}", 9, f"cvn_{e}", K_out[e])
    for v in range(N):
        c.w(f"assign o_{v} = " + " + ".join([f"(l_{v} <<< 2)"] + [f"oc{e}" for e in EDGES_AT[v]]) + ";")
    ins = [('l', N, 6), ('cv', E, 6)] + tin
    return c and (b.text() + c.text() + top(name, ins, [('cvn', E, 6), ('o', N, 14)], ['l', 'cv', 't'], ['l', 't']))


def neural_mux():
    W = {k: v for k, v in json.load(open(os.path.join(D, '..', 'wx_bch15_ms.json'))).items()}
    K = lambda k, i: [q16(W[k][t][i]) for t in range(IT)]
    name = "neural_mux"
    tin = [('t', 1, 3)]
    b = G(name + "_bit", [('l', N, 6), ('cv', E, 6)] + tin, [('vc', E, 6)])
    for e in range(E):
        sel(b, f"base{e}", 9, f"l_{EV[e]}", K('ch', EV[e]))
    for p, (eo, ei) in enumerate(PAIRS):
        sel(b, f"ctr{p}", 9, f"cv_{ei}", K('pair', p))
    for e in range(E):
        b.rs(f"vx{e}", 6, " + ".join([f"base{e}"] + [f"ctr{p}" for p in PAIRS_TO[e]]), 11, 2, 31)
        b.w(f"assign vc_{e} = vx{e};")
    c = G(name + "_chk", [('l', N, 6), ('vc', E, 6)] + tin, [('cvn', E, 6), ('o', N, 14)])
    c.check_nodes("vc_", "cvn")
    for v in range(N):
        sel(c, f"ob{v}", 9, f"l_{v}", K('och', v))
    for e in range(E):
        sel(c, f"oc{e}", 9, f"cvn_{e}", K('out', e))
    for v in range(N):
        c.w(f"assign o_{v} = " + " + ".join([f"ob{v}"] + [f"oc{e}" for e in EDGES_AT[v]]) + ";")
    ins = [('l', N, 6), ('cv', E, 6)] + tin
    return b.text() + c.text() + top(name, ins, [('cvn', E, 6), ('o', N, 14)], ['l', 'cv', 't'], ['l', 't'])


def csd_mul(g, name, x, code):
    """x * w with w = (d1*2^s1 + d2*2^s2)/16 coded as {d1[1:0], s1[2:0], d2[1:0], s2[2:0]} (d: 01=+1, 11=-1,
    00=0). Product at 4 fractional bits of w -> keep 3 fractional bits of the 1+4 = 5: round >> 2."""
    for j, (dh, sl) in enumerate([(9, 7), (4, 2)]):
        g.w(f"wire [1:0] {name}_d{j} = {code}[{dh}:{dh-1}]; wire [2:0] {name}_s{j} = {code}[{sl}:{sl-2}];")
        g.w(f"wire signed [11:0] {name}_x{j} = $signed({{{{6{{{x}[5]}}}}, {x}}}) <<< {name}_s{j};")
        g.w(f"wire signed [11:0] {name}_t{j} = ({name}_d{j} == 2'b01) ? {name}_x{j} : "
            f"(({name}_d{j} == 2'b11) ? -{name}_x{j} : 12'sd0);")
    g.rs(name, 9, f"{name}_t0 + {name}_t1", 12, 2, None)


def neural_csd():
    name = "neural_csd"
    wb = [('wch', N, 10), ('wp', len(PAIRS), 10)]
    wc = [('woc', N, 10), ('wo', E, 10)]
    b = G(name + "_bit", [('l', N, 6), ('cv', E, 6)] + wb, [('vc', E, 6)])
    for e in range(E):
        csd_mul(b, f"base{e}", f"l_{EV[e]}", f"wch_{EV[e]}")
    for p, (eo, ei) in enumerate(PAIRS):
        csd_mul(b, f"ctr{p}", f"cv_{ei}", f"wp_{p}")
    for e in range(E):
        b.rs(f"vx{e}", 6, " + ".join([f"base{e}"] + [f"ctr{p}" for p in PAIRS_TO[e]]), 11, 2, 31)
        b.w(f"assign vc_{e} = vx{e};")
    c = G(name + "_chk", [('l', N, 6), ('vc', E, 6)] + wc, [('cvn', E, 6), ('o', N, 14)])
    c.check_nodes("vc_", "cvn")
    for v in range(N):
        csd_mul(c, f"ob{v}", f"l_{v}", f"woc_{v}")
    for e in range(E):
        csd_mul(c, f"oc{e}", f"cvn_{e}", f"wo_{e}")
    for v in range(N):
        c.w(f"assign o_{v} = " + " + ".join([f"ob{v}"] + [f"oc{e}" for e in EDGES_AT[v]]) + ";")
    ins = [('l', N, 6), ('cv', E, 6)] + wb + wc
    return b.text() + c.text() + top(name, ins, [('cvn', E, 6), ('o', N, 14)],
                                     ['l', 'cv', 'wch', 'wp'], ['l', 'woc', 'wo'])


def csd_code(v16):
    """10-bit code for integer weight v16 (= w * 16, |v16| <= 31) with <= 2 CSD digits."""
    v, digits, s = v16, [], 0
    while v:
        if v & 1:
            d = 2 - (v & 3)          # +1 or -1 (non-adjacent form)
            digits.append((d, s)); v -= d
        v >>= 1; s += 1
    assert len(digits) <= 2, (v16, digits)
    digits += [(0, 0)] * (2 - len(digits))
    enc = lambda d: {1: 0b01, -1: 0b11, 0: 0b00}[d]
    (d1, s1), (d2, s2) = digits
    return (enc(d1) << 8) | (s1 << 5) | (enc(d2) << 3) | s2


if __name__ == '__main__':
    out = [('neural_mux', neural_mux()), ('neural_csd', neural_csd())]
    csd = os.path.join(D, '..', 'xp', 'res', 'bch15_full_csd2.json')
    if os.path.exists(csd):                      # unrolled, hard-wired: the CSD-trained weights of iteration T
        Wc = {k: v[gen.T].tolist() for k, v in xp.load_p(csd).items()}
        out.append(('neural_const_csd', gen.neural(False, Wc, 'neural_const_csd')))
    for prm in ['g1', 'it', 'deg', 'edge']:
        if os.path.exists(os.path.join(D, '..', 'xp', 'res', f'bch15_{prm}.json')):
            out.append((f'sc_{prm}', sc(prm)))
    for name, src in out:
        open(os.path.join(D, name + '.v'), 'w').write(src)
        print('wrote', name)
