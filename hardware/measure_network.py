"""
Whole-network RTL cycle counts for ResNet-20 (plan, publication plan: efficiency metrics).

Runs every conv layer of a trained, exported model through a design's RTL testbench in Icarus, checks the
outputs against the golden model, and records the cycle count. Cycle counts depend on layer shapes and, for
N7, on the pieces kept per block, not on weight or activation values.

    python measure_network.py <design> <export dir> <out.json>
      design: baseline   hardware/hsa_baseline   (HSA, P0/P1; export of a 2-pattern model)
              n6         hardware/pp_bsr       (N1 + N6; pieces export with one piece per block)
              n7         hardware/lsp          (N7; pieces export)

Core NL = 4, NG = 4 (the testbenches' default), as in the Vivado runs.
"""

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'software', 'golden'))
import hsa_golden as hg                                                     # noqa: E402

RTL_FILES = ['pe.sv', 'line_switch.sv', 'pe_group.sv', 'pe_line.sv', 'systolic_array.sv', 'hsa_top.sv']
DESIGNS = {
    'baseline': (os.path.join(HERE, 'hsa_baseline'), os.path.join(HERE, 'hsa_baseline', 'golden', 'make_vectors.py'), []),
    'n6': (os.path.join(HERE, 'pp_bsr'), os.path.join(ROOT, 'software', 'golden', 'make_vectors_n6.py'), []),
    'n7': (os.path.join(HERE, 'lsp'), os.path.join(ROOT, 'software', 'golden', 'make_vectors.py'),
           [os.path.join(HERE, 'lsp', 'sim', 'xpm_memory_tdpram_model.sv')]),
}

# (layer, kernel, Ci, Co, input H = W, stride) for ResNet-20 on CIFAR-10
LAYERS = [('conv1', 3, 3, 16, 32, 1)]
for b in range(3):
    LAYERS += [(f'layer1.{b}.conv1', 3, 16, 16, 32, 1), (f'layer1.{b}.conv2', 3, 16, 16, 32, 1)]
LAYERS += [('layer2.0.conv1', 3, 16, 32, 32, 2), ('layer2.0.conv2', 3, 32, 32, 16, 1),
           ('layer2.0.downsample.0', 1, 16, 32, 32, 2)]
for b in (1, 2):
    LAYERS += [(f'layer2.{b}.conv1', 3, 32, 32, 16, 1), (f'layer2.{b}.conv2', 3, 32, 32, 16, 1)]
LAYERS += [('layer3.0.conv1', 3, 32, 64, 16, 2), ('layer3.0.conv2', 3, 64, 64, 8, 1),
           ('layer3.0.downsample.0', 1, 32, 64, 16, 2)]
for b in (1, 2):
    LAYERS += [(f'layer3.{b}.conv1', 3, 64, 64, 8, 1), (f'layer3.{b}.conv2', 3, 64, 64, 8, 1)]


def tool(name):
    exe = shutil.which(name) or os.path.join(r'C:\iverilog\bin', name + '.exe')
    assert os.path.isfile(exe), f"{name} not found"
    return exe


def load_writer(path, vec_root):
    spec = importlib.util.spec_from_file_location(f"vecwriter_{abs(hash(path))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.VEC_ROOT = vec_root
    return mod


def write_layer(design, mod, L, name, ifm, stride):
    if L['kind'] == '1x1':
        mod.case_1x1(name, L['w'][:, :, 0, 0].astype(np.int64), L['keep'], ifm, stride)
    elif design == 'baseline':
        mod.case_3x3(name, L['w3'].astype(np.int64), L['pidx'], ifm, stride)
    elif design == 'n6':
        pieces = [[hg.block_pieces(int(c)) for c in row] for row in L['codes']]
        assert all(len(p) == 1 for row in pieces for p in row), "N1 + N6 needs one piece per block"
        codes = np.array([[p[0] for p in row] for row in pieces], dtype=np.int64)
        pidx = np.repeat(codes, L['block_size'], axis=0)
        Co, Ci = L['shape'][:2]
        w3 = np.array([[[L['w'][co, ci, r, c] for r, c in hg.ORDER_COLUMN[int(pidx[co, ci])]]
                        for ci in range(Ci)] for co in range(Co)], dtype=np.int64)
        mod.case_3x3(name, w3, codes, L['block_size'], ifm, stride)
    else:
        mod.case_3x3(name, L['w'].astype(np.int64), L['codes'], L['block_size'], ifm, stride)


def main(design, mem_dir, out_json):
    hw, writer_path, models = DESIGNS[design]
    tmp = tempfile.mkdtemp(prefix=f'net_{design}_')
    mod = load_writer(writer_path, tmp)
    img = os.path.join(tmp, 'tb.vvp')
    cmd = [tool('iverilog'), '-g2012', '-o', img] + [os.path.join(hw, 'rtl', f) for f in RTL_FILES] + models + \
          [os.path.join(hw, 'tb', 'tb_hsa_top.sv')]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    rng = np.random.default_rng(7)
    rows = []
    for layer, k, Ci, Co, H, s in LAYERS:
        L = hg.load_layer(mem_dir, layer)
        assert L['shape'][:2] == [Co, Ci], (layer, L['shape'])
        name = layer.replace('.', '_')
        ifm = rng.integers(0, 128, (Ci, H, H))
        t0 = time.time()
        write_layer(design, mod, L, name, ifm, s)
        out = subprocess.run([tool('vvp'), '-n', img, f'+VEC={os.path.join(tmp, name)}'],
                             capture_output=True, text=True, cwd=hw).stdout
        m = re.search(r'Checked (\d+) outputs, (\d+) mismatches, (\d+) cycles', out)
        assert m, out[-400:]
        Ho = (H - 1) // s + 1
        macs_dense = Co * Ci * k * k * Ho * Ho
        nz = int(np.count_nonzero(L['w']))
        rows.append(dict(layer=layer, kernel=k, Ci=Ci, Co=Co, H=H, stride=s, cycles=int(m.group(3)),
                         mismatches=int(m.group(2)), outputs=int(m.group(1)), macs_dense=macs_dense,
                         macs_kept=nz * Ho * Ho))
        print(f"  {design:8s} {layer:24s} {rows[-1]['cycles']:>8,d} cycles  "
              f"{'bit-exact' if rows[-1]['mismatches'] == 0 else 'MISMATCH'}  [{time.time() - t0:.0f}s]", flush=True)
    res = dict(design=design, export=mem_dir, NL=4, NG=4, layers=rows,
               total_cycles=sum(r['cycles'] for r in rows), all_bit_exact=all(r['mismatches'] == 0 for r in rows))
    with open(out_json, 'w') as f:
        json.dump(res, f, indent=1)
    print(f"  {design}: {res['total_cycles']:,d} cycles in total, all bit-exact: {res['all_bit_exact']}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
