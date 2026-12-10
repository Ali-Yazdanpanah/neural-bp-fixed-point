"""Synthesise one decoding iteration of each RTL variant.
  Xilinx 7-series (yosys synth_xilinx): LUT / FF / CARRY4 / DSP48 counts of the combinational engine.
  Multipliers are mapped to logic (-nodsp) in both flows so the variants compare like for like.
  Lattice ECP5-85F (yosys synth_ecp5 + nextpnr-ecp5 place & route): LUT4 count and post-route Fmax of the
  engine between input and output registers (inputs and weights loaded through a shift chain, so all I/O
  is one pin; the weight registers of the programmable variants are counted as storage).
Usage: python synth.py -> synth_results.json"""
import os, re, json, subprocess, sys
D = os.path.dirname(os.path.abspath(__file__))
os.chdir(D)
N, E, P = 15, 32, 48
VARIANTS = {
    'nms_const':    ([('l', N, 6), ('cv', E, 6)], [('cvn', E, 6), ('o', N, 10)]),
    'nms_prog':     ([('l', N, 6), ('cv', E, 6), ('alpha', 1, 6)], [('cvn', E, 6), ('o', N, 10)]),
    'neural_const': ([('l', N, 6), ('cv', E, 6)], [('cvn', E, 6), ('o', N, 14)]),
    'neural_prog':  ([('l', N, 6), ('cv', E, 6), ('wch', N, 6), ('wp', P, 6), ('woc', N, 6), ('wo', E, 6)],
                     [('cvn', E, 6), ('o', N, 14)]),
}


def wrapper(mod, ins, outs, vcw=6):
    """Two pipeline stages, one per half-iteration: input regs -> bit half -> vc regs -> check half -> output regs.
    Inputs (and programmable weights) arrive through a serial shift chain, outputs leave through one."""
    iw = sum(n * w for _, n, w in ins); ow = sum(n * w for _, n, w in outs)
    v = [f"module top_{mod}(input clk, input sin, input load, output sout);",
         f"  reg [{iw-1}:0] sh; always @(posedge clk) sh <= {{sh[{iw-2}:0], sin}};"]
    off, sl = 0, {}
    for nm, n, w in ins:
        sl[nm] = f"sh[{off + n*w - 1}:{off}]"; off += n * w
    bit_w = ['wch', 'wp', 'alpha', 't']; chk_w = ['woc', 'wo', 'alpha', 't']
    bconn = [f".{nm}_f({sl[nm]})" for nm, _, _ in ins if nm in ['l', 'cv'] + bit_w]
    cconn = [f".{nm}_f({sl[nm]})" for nm, _, _ in ins if nm in ['l'] + chk_w]
    v.append(f"  wire [{E*vcw-1}:0] vc_w; reg [{E*vcw-1}:0] vc_r; always @(posedge clk) vc_r <= vc_w;")
    v.append(f"  {mod}_bit ub({', '.join(bconn)}, .vc_f(vc_w));")
    for nm, n, w in outs:
        v.append(f"  wire [{n*w-1}:0] {nm}_w;")
    v.append(f"  {mod}_chk uc({', '.join(cconn)}, .vc_f(vc_r), " + ", ".join(f".{nm}_f({nm}_w)" for nm, _, _ in outs) + ");")
    v.append(f"  reg [{ow-1}:0] ob; always @(posedge clk) ob <= load ? {{{', '.join(nm + '_w' for nm, _, _ in outs)}}} : (ob << 1);")
    v.append(f"  assign sout = ob[{ow-1}];\nendmodule")
    return "\n".join(v), iw, ow + E * vcw


def yosys(script, log):
    r = subprocess.run(['yowasp-yosys', '-p', script], capture_output=True, text=True)
    open(log, 'w').write(r.stdout + r.stderr)
    if r.returncode:
        sys.exit(f'yosys failed, see {log}')
    return r.stdout


def cells(path, names):
    tail = open(path).read()
    out = {}
    for n in names:
        m = re.findall(rf"^\s+(\d+)\s+{n}\s*$", tail, re.M)
        out[n] = int(m[-1]) if m else 0
    return out


EXTRA = {
    'fa3': ([('l', N, 6), ('cv', E, 3), ('t', 1, 3)], [('cvn', E, 3), ('o', N, 10)], 3),
    'sc_g1': ([('l', N, 6), ('cv', E, 6), ('t', 1, 3)], [('cvn', E, 6), ('o', N, 14)], 6),
}
only = sys.argv[1:]
if only:
    VARIANTS = {k: EXTRA[k][:2] for k in only}
res = json.load(open('synth_results.json')) if os.path.exists('synth_results.json') else {}
for mod, (ins, outs) in VARIANTS.items():
    vcw = EXTRA[mod][2] if mod in EXTRA else 6
    r = {}
    # Xilinx: combinational engine only
    yosys(f"read_verilog -sv {mod}.v; synth_xilinx -family xc7 -top {mod} -flatten -nodsp -noiopad; "
          f"tee -o build/{mod}_xc7.stat stat", f'build/{mod}_xc7.log')
    xc = cells(f'build/{mod}_xc7.stat', ['LUT1', 'LUT2', 'LUT3', 'LUT4', 'LUT5', 'LUT6', 'CARRY4', 'DSP48E1', 'MUXF7', 'MUXF8'])
    r['xc7'] = {'LUT': sum(xc[f'LUT{i}'] for i in range(1, 7)), 'CARRY4': xc['CARRY4'], 'DSP48E1': xc['DSP48E1'],
                'MUXF7/8': xc['MUXF7'] + xc['MUXF8']}
    # ECP5: registered wrapper, place and route
    src, iw, ow = wrapper(mod, ins, outs, vcw)
    open(f'build/top_{mod}.v', 'w').write(src)
    yosys(f"read_verilog -sv {mod}.v build/top_{mod}.v; synth_ecp5 -top top_{mod} -nodsp -json build/{mod}.json; "
          f"tee -o build/{mod}_ecp5.stat stat", f'build/{mod}_ecp5.log')
    ec = cells(f'build/{mod}_ecp5.stat', ['LUT4', 'TRELLIS_FF', 'CCU2C', 'MULT18X18D', 'PFUMX', 'L6MUX21'])
    pr = subprocess.run(['yowasp-nextpnr-ecp5', '--quiet', '--85k', '--package', 'CABGA381', '--json', f'build/{mod}.json',
                         '--freq', '100', '--seed', '1', '--timing-allow-fail'], capture_output=True, text=True)
    open(f'build/{mod}_pnr.log', 'w').write(pr.stdout + pr.stderr)
    fm = re.findall(r"Max frequency for clock\s+'[^']+':\s+([\d.]+) MHz", pr.stderr)
    r['ecp5'] = {'LUT4': ec['LUT4'], 'CCU2C': ec['CCU2C'], 'MULT18X18D': ec['MULT18X18D'],
                 'FF_total': ec['TRELLIS_FF'], 'FF_io_and_pipeline': iw + ow,
                 'weight_bits': iw - (N + E) * 6, 'Fmax_MHz': float(fm[-1]) if fm else None}
    res[mod] = r
    print(mod, r, flush=True)
    json.dump(res, open('synth_results.json', 'w'), indent=1)
