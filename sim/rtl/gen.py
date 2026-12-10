"""Generate Verilog for one decoding iteration of BCH(15,11) with 6-bit messages (1 fractional bit).
  nms_const    normalized min-sum, alpha = 11/16 hard-wired (shift-and-add)
  nms_prog     normalized min-sum, alpha a 6-bit input
  neural_const the paper's neural min-sum structure (weights on each channel LLR, each edge pair and each
               output term; 6-bit on a 1/16 grid), weights of training iteration T hard-wired
  neural_prog  the same, every weight a 6-bit input (registers in a real design)
Every datapath is sized to the exact range it can reach. Arithmetic mirrors core.decode / exact.decode_x
bit for bit: round half away from zero, symmetric saturation (checked by verify.py).
Usage: python gen.py"""
import json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ.setdefault('CODE', 'bch15')
import core as C, exact as X

N, E, DC = C.N, C.E, C.DC
EV = C.E_V.tolist()
CHK = C.CHECK_IDX.tolist()
EDGES_AT = [[e for e in range(E) if EV[e] == v] for v in range(N)]
PAIRS = list(zip(X.P_OUT.tolist(), X.P_IN.tolist()))
PAIRS_TO = [[p for p, (eo, ei) in enumerate(PAIRS) if eo == e] for e in range(E)]
T = 1                     # hard-wired weights: training iteration 1 (the second iteration)
ALPHA16 = 11              # 0.6875 = 11/16


def q16(w):
    y = w * 16
    return int(max(-31, min(31, math.copysign(math.floor(abs(y) + 0.5), y))))


def lit(x, w=6):
    return f"{w}'sd{x}" if x >= 0 else f"-{w}'sd{-x}"


class G:
    def __init__(self, name, ins, outs):
        self.L = []
        ports = [f"  input  [{n*w-1}:0] {nm}_f" for nm, n, w in ins] + \
                [f"  output [{n*w-1}:0] {nm}_f" for nm, n, w in outs]
        self.L.append(f"module {name} (\n" + ",\n".join(ports) + ");")
        for nm, n, w in ins:
            for i in range(n):
                self.L.append(f"  wire signed [{w-1}:0] {nm}_{i} = {nm}_f[{(i+1)*w-1}:{i*w}];")
        for nm, n, w in outs:
            for i in range(n):
                self.L.append(f"  wire signed [{w-1}:0] {nm}_{i};")
                self.L.append(f"  assign {nm}_f[{(i+1)*w-1}:{i*w}] = {nm}_{i};")

    def w(self, s):
        self.L.append("  " + s)

    def wire(self, name, width, expr):
        self.w(f"wire signed [{width-1}:0] {name} = {expr};")

    def rs(self, out, ow, expr, pw, k, M):
        """out (ow-bit signed) = sign(p) * min(M, (|p| + 2^(k-1)) >> k), p = expr computed at pw bits.
        M = None when the range can never exceed the output (no comparator)."""
        self.wire(f"{out}_p", pw, expr)
        self.w(f"wire [{pw-1}:0] {out}_a = {out}_p[{pw-1}] ? -{out}_p : {out}_p;")
        r = f"(({out}_a + {pw}'d{1 << (k-1)}) >> {k})" if k else f"{out}_a"
        self.w(f"wire [{pw-1}:0] {out}_r = {r};")
        mag = f"(({out}_r > {pw}'d{M}) ? {pw}'d{M} : {out}_r)" if M is not None else f"{out}_r"
        self.w(f"wire [{pw-1}:0] {out}_m = {mag};")
        self.w(f"wire signed [{ow-1}:0] {out} = {out}_p[{pw-1}] ? -$signed({{1'b0, {out}_m[{ow-2}:0]}}) "
               f": $signed({{1'b0, {out}_m[{ow-2}:0]}});")

    def check_nodes(self, vc, cvn):
        """min-sum: sign = XOR of the other signs, magnitude = smallest other input (two-minimum search)."""
        for c, row in enumerate(CHK):
            for j, e in enumerate(row):
                self.w(f"wire s{c}_{j} = {vc}{e}[5];")
                self.w(f"wire [4:0] a{c}_{j} = s{c}_{j} ? -{vc}{e}[4:0] : {vc}{e}[4:0];")
            self.w(f"wire sp{c} = " + " ^ ".join(f"s{c}_{j}" for j in range(DC)) + ";")
            # two-minimum search as a balanced tree of merges (3 levels for 8 inputs)
            lvl = [(f"a{c}_{j}", "5'd31", f"3'd{j}") for j in range(DC)]
            d = 0
            while len(lvl) > 1:
                nxt = []
                for k in range(0, len(lvl), 2):
                    (a1, a2, ai), (b1, b2, bi) = lvl[k], lvl[k + 1]
                    t = f"t{c}_{d}_{k//2}"
                    self.w(f"wire {t}_s = {b1} < {a1};")
                    self.w(f"wire [4:0] {t}_1 = {t}_s ? {b1} : {a1};")
                    self.w(f"wire [2:0] {t}_i = {t}_s ? {bi} : {ai};")
                    lo = f"({t}_s ? {a1} : {b1})"; o2 = f"({t}_s ? {b2} : {a2})"
                    self.w(f"wire [4:0] {t}_2 = ({lo} < {o2}) ? {lo} : {o2};")
                    nxt.append((f"{t}_1", f"{t}_2", f"{t}_i"))
                lvl = nxt; d += 1
            m1, m2, i1 = lvl[0]
            self.w(f"wire [4:0] m1_{c} = {m1}; wire [4:0] m2_{c} = {m2}; wire [2:0] i1_{c} = {i1};")
            for j, e in enumerate(row):
                mag = f"((i1_{c} == 3'd{j}) ? m2_{c} : m1_{c})"
                self.w(f"assign {cvn}_{e} = (sp{c} ^ s{c}_{j}) ? -$signed({{1'b0, {mag}}}) : $signed({{1'b0, {mag}}});")

    def text(self):
        return "\n".join(self.L + ["endmodule", ""])


def top(name, ins, outs, bit_ins, chk_ins, vcw=6):
    """Combinational iteration = bit-node half -> check-node half (separate modules, so a register can
    go between them)."""
    L = [f"module {name} ("]
    L.append(",\n".join([f"  input  [{n*w-1}:0] {nm}_f" for nm, n, w in ins] +
                        [f"  output [{n*w-1}:0] {nm}_f" for nm, n, w in outs]) + ");")
    L.append(f"  wire [{E*vcw-1}:0] vc_f;")
    L.append(f"  {name}_bit ub(" + ", ".join(f".{p}_f({p}_f)" for p in bit_ins) + ", .vc_f(vc_f));")
    L.append(f"  {name}_chk uc(" + ", ".join(f".{p}_f({p}_f)" for p in chk_ins) +
             ", .vc_f(vc_f), " + ", ".join(f".{nm}_f({nm}_f)" for nm, _, _ in outs) + ");")
    L.append("endmodule\n")
    return "\n".join(L)


def nms(prog):
    name = f"nms_{'prog' if prog else 'const'}"
    wa = [('alpha', 1, 6)] if prog else []
    A = "alpha_0" if prog else lit(ALPHA16)
    b = G(name + "_bit", [('l', N, 6), ('cv', E, 6)] + wa, [('vc', E, 6)])
    # scaled check messages: |cv * a| <= 31*31; (x + 8) >> 4 <= 60, saturate to 31 (const: <= 21, no clamp)
    for e in range(E):
        b.rs(f"wcv{e}", 6, f"cv_{e} * {A}", 11, 4, 31 if prog else None)
    for v in range(N):   # bit-node sum: |l| + dv*31 <= 155 -> 9 bits
        b.wire(f"tot{v}", 9, " + ".join([f"l_{v}"] + [f"wcv{e}" for e in EDGES_AT[v]]))
    for e in range(E):   # extrinsic, saturated to +-31
        b.rs(f"vx{e}", 6, f"tot{EV[e]} - wcv{e}", 9, 0, 31)
        b.w(f"assign vc_{e} = vx{e};")
    c = G(name + "_chk", [('l', N, 6), ('vc', E, 6)] + wa, [('cvn', E, 6), ('o', N, 10)])
    c.check_nodes("vc_", "cvn")
    for e in range(E):
        c.rs(f"wo{e}", 6, f"cvn_{e} * {A}", 11, 4, 31 if prog else None)
    for v in range(N):
        c.w(f"assign o_{v} = " + " + ".join([f"l_{v}"] + [f"wo{e}" for e in EDGES_AT[v]]) + ";")
    ins = [('l', N, 6), ('cv', E, 6)] + wa
    ws = ['alpha'] if prog else []
    return b.text() + c.text() + top(name, ins, [('cvn', E, 6), ('o', N, 10)], ['l', 'cv'] + ws, ['l'] + ws)


def neural(prog, W=None, name=None):
    if W is None:
        W = {k: v[T] for k, v in json.load(open(os.path.join(os.path.dirname(__file__), '..', 'wx_bch15_ms.json'))).items()}
    name = name or f"neural_{'prog' if prog else 'const'}"
    wb = [('wch', N, 6), ('wp', len(PAIRS), 6)] if prog else []
    wc = [('woc', N, 6), ('wo', E, 6)] if prog else []
    wt = (lambda k, i: f"{k}_{i}") if prog else \
         (lambda k, i: lit(q16(W[{'wch': 'ch', 'wp': 'pair', 'woc': 'och', 'wo': 'out'}[k]][i])))
    b = G(name + "_bit", [('l', N, 6), ('cv', E, 6)] + wb, [('vc', E, 6)])
    # products: 6b x 6b (frac 1 x frac 4) -> 11 bits, rounded to frac 3: |x| <= 240 -> 9 bits, never clamps
    for e in range(E):
        b.rs(f"base{e}", 9, f"l_{EV[e]} * {wt('wch', EV[e])}", 11, 2, None)
    for p, (eo, ei) in enumerate(PAIRS):
        b.rs(f"ctr{p}", 9, f"cv_{ei} * {wt('wp', p)}", 11, 2, None)
    for e in range(E):   # sum of <= 4 terms (<= 960) -> 11 bits; back to frac 1, saturate to +-31
        b.rs(f"vx{e}", 6, " + ".join([f"base{e}"] + [f"ctr{p}" for p in PAIRS_TO[e]]), 11, 2, 31)
        b.w(f"assign vc_{e} = vx{e};")
    c = G(name + "_chk", [('l', N, 6), ('vc', E, 6)] + wc, [('cvn', E, 6), ('o', N, 14)])
    c.check_nodes("vc_", "cvn")
    for v in range(N):
        c.rs(f"ob{v}", 9, f"l_{v} * {wt('woc', v)}", 11, 2, None)
    for e in range(E):
        c.rs(f"oc{e}", 9, f"cvn_{e} * {wt('wo', e)}", 11, 2, None)
    for v in range(N):   # output: <= 5 terms (<= 1200) -> 12 bits
        c.w(f"assign o_{v} = " + " + ".join([f"ob{v}"] + [f"oc{e}" for e in EDGES_AT[v]]) + ";")
    ins = [('l', N, 6), ('cv', E, 6)] + wb + wc
    return b.text() + c.text() + top(name, ins, [('cvn', E, 6), ('o', N, 14)],
                                     ['l', 'cv'] + [x[0] for x in wb], ['l'] + [x[0] for x in wc])


if __name__ == '__main__':
    d = os.path.dirname(os.path.abspath(__file__))
    for name, src in [('nms_const', nms(False)), ('nms_prog', nms(True)),
                      ('neural_const', neural(False)), ('neural_prog', neural(True))]:
        open(os.path.join(d, name + '.v'), 'w').write(src)
    print('pairs', len(PAIRS), 'edges', E, 'max dv', max(len(x) for x in EDGES_AT))
