"""Same-device check on Lattice ECP5-85F: LUT4 / CCU2C counts and post-route Fmax over several nextpnr seeds.
Usage: python seeds.py [SEEDS]  -> seeds_results.json (run synth.py first for the 7-series numbers)"""
import os, re, json, subprocess, sys, importlib.util
D = os.path.dirname(os.path.abspath(__file__)); os.chdir(D)
src = open('synth.py').read().split("only = sys.argv[1:]")[0]
ns = {'__file__': os.path.join(D, 'synth.py')}; exec(src, ns)
MODS = {**{k: (*v, 6) for k, v in ns['VARIANTS'].items()}, **ns['EXTRA']}
SEEDS = range(1, int(sys.argv[1]) + 1) if len(sys.argv) > 1 else range(1, 6)
out = json.load(open('seeds_results.json')) if os.path.exists('seeds_results.json') else {}
for mod, (ins, outs, vcw) in MODS.items():
    r = out.setdefault(mod, {'fmax': {}})
    if not os.path.exists(f'build/{mod}.json'):
        s, iw, ow = ns['wrapper'](mod, ins, outs, vcw)
        open(f'build/top_{mod}.v', 'w').write(s)
        ns['yosys'](f"read_verilog -sv {mod}.v build/top_{mod}.v; synth_ecp5 -top top_{mod} -nodsp -json build/{mod}.json; "
                    f"tee -o build/{mod}_ecp5.stat stat", f'build/{mod}_ecp5.log')
    ec = ns['cells'](f'build/{mod}_ecp5.stat', ['LUT4', 'TRELLIS_FF', 'CCU2C'])
    r.update(LUT4=ec['LUT4'], CCU2C=ec['CCU2C'], FF=ec['TRELLIS_FF'])
    for sd in SEEDS:
        if str(sd) in r['fmax']: continue
        p = subprocess.run(['yowasp-nextpnr-ecp5', '--quiet', '--85k', '--package', 'CABGA381', '--json', f'build/{mod}.json',
                            '--freq', '100', '--seed', str(sd), '--timing-allow-fail'], capture_output=True, text=True)
        fm = re.findall(r"Max frequency for clock\s+'[^']+':\s+([\d.]+) MHz", p.stderr)
        r['fmax'][str(sd)] = float(fm[-1]) if fm else None
        json.dump(out, open('seeds_results.json', 'w'), indent=1)
        print(mod, sd, r['fmax'][str(sd)], flush=True)
