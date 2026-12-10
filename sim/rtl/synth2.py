"""Xilinx 7-series LUT counts (yosys synth_xilinx -nodsp) for the gen2.py variants.
Usage: python synth2.py variant... -> merges into synth2_results.json"""
import os, re, sys, json, subprocess
D = os.path.dirname(os.path.abspath(__file__))
os.chdir(D)
os.makedirs('build', exist_ok=True)
path = 'synth2_results.json'
res = json.load(open(path)) if os.path.exists(path) else {}
for mod in sys.argv[1:]:
    st = f'build/{mod}_xc7.stat'
    r = subprocess.run(['yowasp-yosys', '-q', '-p', f'read_verilog -sv {mod}.v; synth_xilinx -family xc7 -top {mod} '
                        f'-flatten -nodsp -noiopad; tee -o {st} stat'], capture_output=True, text=True)
    if r.returncode:
        print(mod, 'FAILED', r.stderr[-500:]); continue
    t = open(st).read()
    n = lambda c: sum(int(x) for x in re.findall(rf"^\s+(\d+)\s+{c}\s*$", t, re.M))
    res[mod] = {'LUT': sum(n(f'LUT{i}') for i in range(1, 7)), 'CARRY4': n('CARRY4'),
                'MUXF7/8': n('MUXF7') + n('MUXF8')}
    print(mod, res[mod], flush=True)
    json.dump(res, open(path, 'w'), indent=1)
