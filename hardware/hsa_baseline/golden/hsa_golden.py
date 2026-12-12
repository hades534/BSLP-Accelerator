"""
Bit-exact golden model for the HSA accelerator (Phase 3).

Two independent integer reference computations:

  conv_ref()        plain direct convolution on the dense INT8 kernel rebuilt
                    from the .mem files (what the layer SHOULD compute)
  hsa_conv3x3()     the same convolution computed the way HSA does it:
                    weights in column order (w1, w2, w3 = kernel columns 0, 1, 2;
                    PE_k holds w_k), and the line switch routes kernel row
                    k (P0) or 2-k (P1) to PE_k (paper Fig. 6, Fig. 7)
  hsa_conv1x1()     1x1 mode: each PE group handles 3 consecutive input
                    channels (paper Sec. IV-B5)

RTL outputs must match these values exactly. Everything is integer (int64
accumulation, a superset of the RTL's 32-bit psum), so there are no rounding
questions.

Usage:
    python golden/hsa_golden.py                 # self-test on random data
    python golden/hsa_golden.py <hardware_mem>  # also checks every layer of an export
"""

import os
import re
import sys

import numpy as np

# ── .mem parsing ──────────────────────────────────────────────────────────

def _read_lines(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith('//')]


def read_hex_int8(path):
    """Hex bytes (two's complement) -> np.int8 array."""
    return np.array([int(h, 16) for h in _read_lines(path)], dtype=np.uint8).view(np.int8)


def read_meta(path):
    meta = {}
    for ln in _read_lines(path):
        k, _, v = ln.partition(':')
        meta[k.strip()] = v.strip()
    meta['shape'] = [int(x) for x in re.findall(r'\d+', meta['shape'])]
    meta['scale'] = float(meta['scale'])
    return meta


# Kernel positions of w1, w2, w3 for each pattern
ORDER_COLUMN = {0: [(0, 0), (1, 1), (2, 2)],      # paper Fig. 4 (current exporter)
                1: [(2, 0), (1, 1), (0, 2)]}
ORDER_LEGACY = {0: [(0, 0), (1, 1), (2, 2)],      # exports made before 2026-09-28 (R2–R4)
                1: [(0, 2), (1, 1), (2, 0)]}


def load_layer(mem_dir, layer):
    """
    Load one exported layer. `layer` is the module name ('layer1.0.conv1') or file stem.
    Returns dict: kind, shape, scale, w (dense int8 [Co,Ci,k,k]),
                  plus w3 [Co,Ci,3] and pidx [Co,Ci] for 3x3 layers.
    """
    stem = layer.replace('.', '_')
    meta = read_meta(os.path.join(mem_dir, f'{stem}_meta.txt'))
    Co, Ci, kh, kw = meta['shape']
    vals = read_hex_int8(os.path.join(mem_dir, f'{stem}_weights.mem'))
    w = np.zeros((Co, Ci, kh, kw), dtype=np.int8)
    out = dict(name=layer, shape=meta['shape'], scale=meta['scale'])

    if (kh, kw) == (3, 3):
        rows = _read_lines(os.path.join(mem_dir, f'{stem}_pattern_idx.mem'))
        pidx = np.array([[int(c) for c in r] for r in rows], dtype=np.int64)
        assert pidx.shape == (Co, Ci), (pidx.shape, (Co, Ci))
        assert vals.size == Co * Ci * 3, vals.size
        order = ORDER_COLUMN if meta.get('weight_order') == 'column' else ORDER_LEGACY
        w3 = vals.reshape(Co, Ci, 3)
        for co in range(Co):
            for ci in range(Ci):
                for k, (r, c) in enumerate(order[pidx[co, ci]]):
                    w[co, ci, r, c] = w3[co, ci, k]
        # Re-express in column order, whatever the file order was
        w3c = np.stack([np.stack([[w[co, ci, r, c] for (r, c) in ORDER_COLUMN[pidx[co, ci]]]
                                  for ci in range(Ci)]) for co in range(Co)])
        out.update(kind='3x3', w=w, w3=w3c.astype(np.int8), pidx=pidx,
                   legacy_order=(order is ORDER_LEGACY))
    elif (kh, kw) == (1, 1):
        rows = _read_lines(os.path.join(mem_dir, f'{stem}_nm_idx.mem'))
        keep = np.array([[c == '1' for c in r] for r in rows])
        assert keep.shape == (Co, Ci) and keep.sum() == vals.size
        w[:, :, 0, 0][keep] = vals                    # row-major (co, ci) order, as exported
        out.update(kind='1x1', w=w, keep=keep)
    else:
        raise ValueError(f'unsupported kernel {kh}x{kw}')
    return out


# ── reference computations ────────────────────────────────────────────────

def conv_ref(ifm, w, stride=1, pad=1):
    """Direct integer convolution. ifm [Ci,H,W] int, w [Co,Ci,k,k] int -> [Co,Ho,Wo] int64."""
    ifm = ifm.astype(np.int64)
    w = w.astype(np.int64)
    Co, Ci, k, _ = w.shape
    x = np.pad(ifm, ((0, 0), (pad, pad), (pad, pad)))
    Ho = (x.shape[1] - k) // stride + 1
    Wo = (x.shape[2] - k) // stride + 1
    out = np.zeros((Co, Ho, Wo), dtype=np.int64)
    for r in range(k):
        for c in range(k):
            patch = x[:, r:r + stride * Ho:stride, c:c + stride * Wo:stride]     # [Ci,Ho,Wo]
            out += np.einsum('oi,ihw->ohw', w[:, :, r, c], patch)
    return out


def line_switch(pattern, rows):
    """LS module: P0 passes (row0,row1,row2); P1 swaps aline1 and aline3."""
    return rows if pattern == 0 else (rows[2], rows[1], rows[0])


def hsa_conv3x3(ifm, w3, pidx, stride=1, pad=1):
    """
    3x3 sparse conv, computed the way HSA does it.
    For output (co, y, x) and input channel ci, the PE group sees the three padded
    IFM rows y*s+0..2. The LS reorders them by pattern, and PE_k multiplies w3[k]
    by element (x*s + k) of its routed row (the column offset k is the systolic
    delay / xvalid window). The PE chain adds the 3 products, and the line adder
    and global adder sum over ci.
    """
    ifm = ifm.astype(np.int64)
    Co, Ci, _ = w3.shape
    x = np.pad(ifm, ((0, 0), (pad, pad), (pad, pad)))
    Ho = (x.shape[1] - 3) // stride + 1
    Wo = (x.shape[2] - 3) // stride + 1
    out = np.zeros((Co, Ho, Wo), dtype=np.int64)
    for co in range(Co):
        for ci in range(Ci):
            for oy in range(Ho):
                alines = tuple(x[ci, oy * stride + r] for r in range(3))
                slines = line_switch(int(pidx[co, ci]), alines)
                for ox in range(Wo):
                    psum = 0
                    for k in range(3):                         # PE1 -> PE2 -> PE3
                        psum += int(w3[co, ci, k]) * int(slines[k][ox * stride + k])
                    out[co, oy, ox] += psum
    return out


def hsa_conv1x1(ifm, w, stride=1):
    """1x1 mode: PE_k of a group holds the weight of input channel 3g+k (paper Sec. IV-B5)."""
    ifm = ifm.astype(np.int64)[:, ::stride, ::stride]
    Co, Ci = w.shape[0], w.shape[1]
    out = np.zeros((Co,) + ifm.shape[1:], dtype=np.int64)
    for co in range(Co):
        for g in range(0, Ci, 3):                               # one PE group = 3 channels
            for k in range(3):
                if g + k < Ci:
                    out[co] += int(w[co, g + k, 0, 0]) * ifm[g + k]
    return out


def run_layer(layer, ifm, stride=1):
    """Golden OFM for a loaded layer (uses the HSA-dataflow model)."""
    if layer['kind'] == '3x3':
        return hsa_conv3x3(ifm, layer['w3'], layer['pidx'], stride=stride, pad=1)
    return hsa_conv1x1(ifm, layer['w'], stride=stride)


def write_hex(path, arr, width_bits):
    """Write ints as fixed-width two's-complement hex, one per line ($readmemh format)."""
    digits = width_bits // 4
    mask = (1 << width_bits) - 1
    with open(path, 'w') as f:
        for v in np.asarray(arr).flatten():
            f.write(f"{int(v) & mask:0{digits}X}\n")


# ── self test ─────────────────────────────────────────────────────────────

def _self_test(mem_dir=None):
    import tempfile
    rng = np.random.default_rng(0)
    fails = []

    def check(cond, msg):
        print(("  [PASS] " if cond else "  [FAIL] ") + msg)
        if not cond:
            fails.append(msg)

    print("1. HSA dataflow == direct conv on random P0/P1 layers")
    for (Co, Ci, H, W, s) in [(4, 4, 4, 4, 1), (8, 5, 7, 6, 1), (6, 3, 8, 8, 2), (16, 16, 32, 32, 1)]:
        pidx = rng.integers(0, 2, (Co, Ci))
        w3 = rng.integers(-128, 128, (Co, Ci, 3)).astype(np.int8)
        w = np.zeros((Co, Ci, 3, 3), dtype=np.int8)
        for co in range(Co):
            for ci in range(Ci):
                for k, (r, c) in enumerate(ORDER_COLUMN[pidx[co, ci]]):
                    w[co, ci, r, c] = w3[co, ci, k]
        ifm = rng.integers(-128, 128, (Ci, H, W))
        check(np.array_equal(hsa_conv3x3(ifm, w3, pidx, s), conv_ref(ifm, w, s)),
              f"3x3 Co={Co} Ci={Ci} {H}x{W} stride {s}")

    print("2. 1x1 mode == direct conv")
    w = (rng.integers(-128, 128, (8, 16, 1, 1)) * (rng.random((8, 16, 1, 1)) < .5)).astype(np.int8)
    ifm = rng.integers(-128, 128, (16, 16, 16))
    check(np.array_equal(hsa_conv1x1(ifm, w, 2), conv_ref(ifm, w, 2, pad=0)), "1x1 Co=8 Ci=16 stride 2")

    print("3. Export -> load round trip (uses kaggle_runner's exporter)")
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), 'software'))
        import torch
        import kaggle_runner as kr
        from pruning.kahp import diagonal_mask, nm_mask
        tmp = tempfile.mkdtemp(prefix='golden_')
        wt = torch.randn(8, 6, 3, 3)
        mask, _ = diagonal_mask(wt)
        wt = wt * mask
        kr.export_layer_3x3(wt, mask, 'test.conv', tmp)
        L = load_layer(tmp, 'test.conv')
        q, _ = kr.quantize_to_int8(wt)
        check(np.array_equal(L['w'], q.numpy()), "3x3 dense weights rebuilt exactly (P0 and P1 kernels)")
        w1 = torch.randn(8, 16, 1, 1)
        m1 = nm_mask(w1)
        w1 = w1 * m1
        kr.export_layer_1x1(w1, m1.view(8, 16), 'test.ds', tmp)
        L1 = load_layer(tmp, 'test.ds')
        q1, _ = kr.quantize_to_int8(w1)
        check(np.array_equal(L1['w'], q1.numpy()), "1x1 dense weights rebuilt exactly")
    except ImportError as e:
        print(f"  [SKIP] round trip needs torch: {e}")

    if mem_dir:
        print(f"4. Every layer in {mem_dir}")
        stems = sorted(f[:-9] for f in os.listdir(mem_dir) if f.endswith('_meta.txt'))
        for stem in stems:
            L = load_layer(mem_dir, stem)
            Co, Ci = L['shape'][:2]
            ifm = rng.integers(-128, 128, (Ci, 8, 8))
            ok = np.array_equal(run_layer(L, ifm), conv_ref(ifm, L['w'], 1, 1 if L['kind'] == '3x3' else 0))
            tag = ' (legacy row order)' if L.get('legacy_order') else ''
            check(ok, f"{stem} [{Co}x{Ci} {L['kind']}]{tag}")

    print("\nALL GOLDEN TESTS PASSED" if not fails else f"\n{len(fails)} FAILURE(S)")
    return not fails


if __name__ == '__main__':
    ok = _self_test(sys.argv[1] if len(sys.argv) > 1 else None)
    sys.exit(0 if ok else 1)
