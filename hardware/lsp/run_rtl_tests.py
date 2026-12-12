"""
Run every RTL testbench with Icarus Verilog and print a summary (N1 + N6 hardware).

    cd hardware/lsp
    python run_rtl_tests.py              # unit tests + every vector case, at NL=4 and NL=8
    python run_rtl_tests.py t0 r0        # only the vector cases whose names start with these

Requires Icarus Verilog 12+ (Windows: `winget install Icarus.Verilog`, installs to C:\\iverilog).
Regenerate the vectors with:  python ../software/golden/make_vectors.py [<export of a block-shared model>]
Only N6-format cases (with c.hex) are run. A case whose block size is not a multiple of NL is
reported as SKIP for that core size: its kernels cannot share a Line Switch there.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RTL = ['pe.sv', 'line_switch.sv', 'pe_group.sv', 'pe_line.sv', 'systolic_array.sv', 'hsa_top.sv']


def find_tool(name):
    exe = shutil.which(name)
    for cand in (os.path.join(r'C:\iverilog\bin', name + '.exe'), os.path.join(r'C:\iverilog\bin', name)):
        if not exe and os.path.isfile(cand):
            exe = cand
    if not exe:
        sys.exit(f"'{name}' not found. Install Icarus Verilog (winget install Icarus.Verilog).")
    return exe


def compile_tb(iverilog, out, tb, rtl, params=()):
    # Icarus has no Xilinx XPM library: hsa_top's pass-table RAM uses the behavioural model in sim/
    sim_models = [os.path.join(HERE, 'sim', 'xpm_memory_tdpram_model.sv')] if 'hsa_top.sv' in rtl else []
    cmd = [iverilog, '-g2012', '-o', out] + [f'-P{tb[:-3]}.{p}' for p in params] + \
          [os.path.join(HERE, 'rtl', f) for f in rtl] + sim_models + \
          [os.path.join(HERE, 'tb', tb)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"Compile failed for {tb}:\n{r.stdout}{r.stderr}")


def run(vvp, image, *args):
    t0 = time.time()
    r = subprocess.run([vvp, '-n', image, *args], capture_output=True, text=True, cwd=HERE)
    return r.stdout + r.stderr, time.time() - t0


def main():
    iverilog, vvp = find_tool('iverilog'), find_tool('vvp')
    tmp = tempfile.mkdtemp(prefix='hsa_rtl_')
    results = []

    # Unit tests
    for tb, rtl in [('tb_pe.sv', ['pe.sv']), ('tb_systolic_array.sv', RTL[:5])]:
        img = os.path.join(tmp, tb + '.vvp')
        compile_tb(iverilog, img, tb, rtl)
        out, dt = run(vvp, img)
        ok = ('PASSED' in out) and ('FAIL' not in out.replace('0 failures', ''))
        results.append((tb, ok, '', dt))

    # Full-layer cases against the golden model, in the small default core and
    # in the paper's ZCU102 configuration (NL=8 lines, NG=4 groups)
    vec_root = os.path.join(HERE, 'tb', 'vectors')
    prefixes = sys.argv[1:]
    for nl, ng in [(4, 4), (8, 4)]:
        img = os.path.join(tmp, f'tb_hsa_top_{nl}x{ng}.vvp')
        compile_tb(iverilog, img, 'tb_hsa_top.sv', RTL, (f'NL={nl}', f'NG={ng}'))
        for case in sorted(os.listdir(vec_root)):
            if prefixes and not any(case.startswith(p) for p in prefixes):
                continue
            if not os.path.isfile(os.path.join(vec_root, case, 'c.hex')):
                continue                             # pre-N6 vector format
            out, dt = run(vvp, img, f'+VEC=tb/vectors/{case}')
            if '[SKIP]' in out:
                results.append((f'NL{nl}/NG{ng} {case}', None, out.split('[SKIP]')[1].strip()[:70], dt))
                continue
            m = re.search(r'Checked (\d+) outputs, (\d+) mismatches, (\d+) cycles', out)
            ok = bool(m) and m.group(2) == '0'
            info = f"{m.group(1)} outputs, {m.group(2)} mismatches, {m.group(3)} cycles" if m else out.strip()[-200:]
            results.append((f'NL{nl}/NG{ng} {case}', ok, info, dt))

    print(f"\n{'Test':34s} {'Result':7s} Details")
    print('-' * 90)
    for name, ok, info, dt in results:
        print(f"{name:34s} {'SKIP' if ok is None else 'PASS' if ok else 'FAIL':7s} {info}  [{dt:.0f}s]")
    n_fail = sum(ok is False for _, ok, _, _ in results)
    print('-' * 90)
    print('ALL RTL TESTS PASSED' if n_fail == 0 else f'{n_fail} RTL TEST(S) FAILED')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
