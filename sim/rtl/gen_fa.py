"""RTL for the learned 3-bit message alphabet (experiment 3), BCH(15,11), one iteration of a folded engine.
Messages are 3 bits: {sign, 2-bit magnitude index}. Channel LLRs stay 6-bit (1 fractional bit).
Bit node: reconstruct each incoming index to a level (5 hard-wired level sets, picked by iteration index t,
2 fractional bits), add, subtract own, requantise |extrinsic| with 3 thresholds (also picked by t).
Check node: XOR of signs and a two-minimum search over 2-bit indices. No multipliers anywhere.
Usage: python gen_fa.py  -> fa3.v ;  python gen_fa.py verify FRAMES  (bit-exact against exp3.fa_decode)"""
import os, sys, json
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
os.environ.setdefault('CODE', 'bch15')
from gen import G, N, E, EV, EDGES_AT, CHK
DC = len(CHK[0])
QP = json.load(open(os.path.join(D, '..', 'xp', 'res', 'bch15_exp3_qparams.json')))
R, TH = QP['r_q4'], QP['th_q4']          # integers in units of 1/4, [t][k]
T = 5


def build():
    name = 'fa3'
    t_in = [('t', 1, 3)]
    b = G(name + '_bit', [('l', N, 6), ('cv', E, 3)] + t_in, [('vc', E, 3)])
    # level table and thresholds for this iteration (5-way constant mux)
    for k in range(3):
        b.w(f"reg [6:0] lv{k}; reg [8:0] th{k};")
    b.w("always @* case (t_0) " + " ".join(
        f"3'd{t}: begin " + " ".join(f"lv{k} = 7'd{R[t][k]}; th{k} = 9'd{TH[t][k]};" for k in range(3)) + " end"
        for t in range(T)) + " default: begin lv0 = 0; lv1 = 0; lv2 = 0; th0 = 0; th1 = 0; th2 = 0; end endcase")
    for e in range(E):
        b.w(f"wire [1:0] m{e} = cv_{e}[1:0]; wire s{e} = cv_{e}[2];")
        b.w(f"wire [6:0] a{e} = (m{e} == 2'd1) ? lv0 : (m{e} == 2'd2) ? lv1 : (m{e} == 2'd3) ? lv2 : 7'd0;")
        b.w(f"wire signed [9:0] r{e} = s{e} ? -$signed({{3'b0, a{e}}}) : $signed({{3'b0, a{e}}});")
    for v in range(N):   # quarter units: l (half units) << 1; |tot| <= 62 + 4*127 -> 10 bits signed
        b.w(f"wire signed [9:0] tot{v} = (l_{v} <<< 1) + " + " + ".join(f"r{e}" for e in EDGES_AT[v]) + ";")
    for e in range(E):
        b.w(f"wire signed [9:0] x{e} = tot{EV[e]} - r{e};")
        b.w(f"wire [9:0] ax{e} = x{e}[9] ? -x{e} : x{e};")
        b.w(f"wire [1:0] q{e} = (ax{e} >= th0) + (ax{e} >= th1) + (ax{e} >= th2);")
        b.w(f"assign vc_{e} = {{x{e}[9], q{e}}};")
    c = G(name + '_chk', [('l', N, 6), ('vc', E, 3)] + t_in, [('cvn', E, 3), ('o', N, 10)])
    for k in range(3):
        c.w(f"reg [6:0] lo{k};")
    c.w("always @* case (t_0) " + " ".join(
        f"3'd{t}: begin " + " ".join(f"lo{k} = 7'd{R[min(t + 1, T - 1)][k]};" for k in range(3)) + " end"
        for t in range(T)) + " default: begin lo0 = 0; lo1 = 0; lo2 = 0; end endcase")
    for ci, row in enumerate(CHK):
        for j, e in enumerate(row):
            c.w(f"wire s{ci}_{j} = vc_{e}[2]; wire [1:0] a{ci}_{j} = vc_{e}[1:0];")
        c.w(f"wire sp{ci} = " + " ^ ".join(f"s{ci}_{j}" for j in range(DC)) + ";")
        lvl = [(f"a{ci}_{j}", "2'd3", f"3'd{j}") for j in range(DC)]
        d = 0
        while len(lvl) > 1:                            # same tree of two-minimum merges as gen.py
            nxt = []
            for k in range(0, len(lvl), 2):
                (a1, a2, ai), (b1, b2, bi) = lvl[k], lvl[k + 1]
                tn = f"t{ci}_{d}_{k // 2}"
                c.w(f"wire {tn}_s = {b1} < {a1};")
                c.w(f"wire [1:0] {tn}_1 = {tn}_s ? {b1} : {a1}; wire [2:0] {tn}_i = {tn}_s ? {bi} : {ai};")
                lo, o2 = f"({tn}_s ? {a1} : {b1})", f"({tn}_s ? {b2} : {a2})"
                c.w(f"wire [1:0] {tn}_2 = ({lo} < {o2}) ? {lo} : {o2};")
                nxt.append((f"{tn}_1", f"{tn}_2", f"{tn}_i"))
            lvl = nxt; d += 1
        m1, m2, i1 = lvl[0]
        for j, e in enumerate(row):
            c.w(f"assign cvn_{e} = {{sp{ci} ^ s{ci}_{j}, ({i1} == 3'd{j}) ? {m2} : {m1}}};")
    for e in range(E):
        c.w(f"wire [6:0] b{e} = (cvn_{e}[1:0] == 2'd1) ? lo0 : (cvn_{e}[1:0] == 2'd2) ? lo1 : "
            f"(cvn_{e}[1:0] == 2'd3) ? lo2 : 7'd0;")
        c.w(f"wire signed [9:0] y{e} = cvn_{e}[2] ? -$signed({{3'b0, b{e}}}) : $signed({{3'b0, b{e}}});")
    for v in range(N):
        c.w(f"assign o_{v} = (l_{v} <<< 1) + " + " + ".join(f"y{e}" for e in EDGES_AT[v]) + ";")
    from gen import top
    return b.text() + c.text() + top(name, [('l', N, 6), ('cv', E, 3), ('t', 1, 3)], [('cvn', E, 3), ('o', N, 10)],
                                     ['l', 'cv', 't'], ['l', 't'], vcw=3)


def verify(frames):
    import torch
    sys.path.insert(0, os.path.join(D, '..', 'xp'))
    import xp, verify as V
    src = open(os.path.join(D, '..', 'xp', 'exp3.py')).read().split("torch.manual_seed(3)")[0]
    e3 = type(sys)('e3'); exec(compile(src, 'exp3.py', 'exec'), e3.__dict__)
    C = xp.C
    r = torch.tensor(R).float() / 4; th = torch.tensor(TH).float() / 4
    exe = V.build('fa3', [('l', 6), ('cv', 3), ('t', 3)], [('cvn', 3), ('o', 10)])
    torch.manual_seed(8); rep = {}
    for snr in [2.0, 4.0, 6.0]:
        cw = C.random_codewords(frames); l = C.channel(cw, snr)
        li = (C.quant(torch.clamp(l, -1e3, 1e3), 6, 1) * 2).round().int().tolist()
        # reference: fa_decode internals, iteration by iteration
        lq = C.quant(torch.clamp(l, -1e3, 1e3), 6, 1)
        ci = torch.zeros(frames, E, dtype=torch.long); cs = torch.ones(frames, E)
        cv = [[0] * E for _ in range(frames)]; bad = 0
        for t in range(T):
            out = V.run(exe, [(li, 6), (cv, 3), ([[t]] * frames, 3)])
            cv = [[x & 7 for x in row] for row in V.unpack([o[0] for o in out], E, 3).tolist()]
            o_r = V.unpack([o[1] for o in out], N, 10)
            lev = torch.cat([torch.zeros(1), r[t]]); val = cs * lev[ci]
            tot = lq + val @ C.V2E.T; ext = tot[:, C.E_V] - val
            mag = (ext.abs()[..., None] >= th[t]).sum(-1); sgn = torch.where(ext >= 0, 1.0, -1.0)
            g, gs = mag[:, C.CHECK_IDX], sgn[:, C.CHECK_IDX]
            sp = gs.prod(-1, keepdim=True) * gs
            m1, i1 = g.min(-1, keepdim=True); m2 = g.scatter(-1, i1, 99).min(-1, keepdim=True).values
            ci = torch.where(torch.arange(DC) == i1, m2, m1).reshape(frames, E); cs = sp.reshape(frames, E)
            lev_o = torch.cat([torch.zeros(1), r[min(t + 1, T - 1)]])
            o_m = lq + (cs * lev_o[ci]) @ C.V2E.T
            bad += int((o_r != (o_m * 4).round().int()).any(1).sum())
        rep[snr] = bad
    print('fa3', rep)
    json.dump({'fa3': {'frames_per_snr': frames, 'iterations': 5, 'frames_with_mismatch': rep}},
              open(os.path.join(D, 'verify_fa.json'), 'w'))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'verify':
        verify(int(sys.argv[2]))
    else:
        open(os.path.join(D, 'fa3.v'), 'w').write(build()); print('wrote fa3')
