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
  hsa_conv3x3_pieces()  N7: every kernel runs as one pass per kept piece of its
                    block (each pass is an ordinary pattern pass), and the passes add up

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


# Row read by PE1, PE2, PE3 for each pattern code (plan Step 5.1)
LS_ROUTES = {0: (0, 1, 2),      # P0
             1: (2, 1, 0),      # P1
             2: (0, 2, 1),      # P2
             3: (1, 0, 2),      # P3
             4: (1, 2, 0),      # P4
             5: (2, 0, 1)}      # P5

# Kernel positions of w1, w2, w3 for each pattern: w_k is in kernel column k (paper Fig. 4)
ORDER_COLUMN = {p: [(r, c) for c, r in enumerate(route)] for p, route in LS_ROUTES.items()}
ORDER_LEGACY = {0: [(0, 0), (1, 1), (2, 2)],      # exports made before 2026-09-28 (R2–R4)
                1: [(0, 2), (1, 1), (2, 0)]}

# N7 families (pruning/patterns.py): each tiles the 3x3 kernel. Block code bit 3 = family,
# bits 0-2 = pieces kept, run in bit order.
FAMILIES = [(0, 4, 5), (1, 2, 3)]


def block_pieces(code):
    f, bits = code >> 3, code & 7
    return [FAMILIES[f][c] for c in range(3) if (bits >> c) & 1]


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

    if (kh, kw) == (3, 3) and meta.get('format') == 'pieces':
        G = int(meta['block_size'])
        rows = _read_lines(os.path.join(mem_dir, f'{stem}_block_code.mem'))
        codes = np.array([[int(c, 16) for c in r] for r in rows], dtype=np.int64)
        assert codes.shape == (Co // G, Ci), (codes.shape, (Co // G, Ci))
        pos = 0
        for co in range(Co):
            for ci in range(Ci):
                for p in block_pieces(int(codes[co // G, ci])):
                    for r, c in ORDER_COLUMN[p]:
                        w[co, ci, r, c] = vals[pos]
                        pos += 1
        assert pos == vals.size, (pos, vals.size)
        out.update(kind='pieces', w=w, codes=codes, block_size=G)
    elif (kh, kw) == (3, 3):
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
    """LS module: each PE reads the row given by the pattern's route."""
    return tuple(rows[r] for r in LS_ROUTES[pattern])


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


def hsa_conv3x3_pieces(ifm, w, codes, block_size, stride=1, pad=1):
    """
    N7: kernel (co, ci) runs one ordinary pattern pass per piece of its block code
    codes[co // block_size, ci]. Each pass loads that piece's 3 weights (column order)
    and its route into the PE group; the passes accumulate into the same output, as
    input channels already do.
    """
    Co, Ci = w.shape[:2]
    out = np.zeros((Co,) + conv_ref(ifm[:1], w[:1, :1], stride, pad).shape[1:], dtype=np.int64)
    for p_slot in range(3):                                    # pass j runs the j-th piece of every block
        w3 = np.zeros((Co, Ci, 3), dtype=np.int64)
        pidx = np.zeros((Co, Ci), dtype=np.int64)
        for co in range(Co):
            for ci in range(Ci):
                pieces = block_pieces(int(codes[co // block_size, ci]))
                if p_slot < len(pieces):
                    pidx[co, ci] = pieces[p_slot]
                    w3[co, ci] = [w[co, ci, r, c] for r, c in ORDER_COLUMN[pieces[p_slot]]]
        out += hsa_conv3x3(ifm, w3, pidx, stride, pad)          # a block without this pass adds 0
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
    if layer['kind'] == 'pieces':
        return hsa_conv3x3_pieces(ifm, layer['w'], layer['codes'], layer['block_size'], stride=stride)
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

    print("1b. HSA dataflow == direct conv on random P0-P5 layers")
    for (Co, Ci, H, W, s) in [(6, 6, 5, 5, 1), (8, 5, 7, 6, 1), (6, 3, 8, 8, 2)]:
        pidx = rng.integers(0, 6, (Co, Ci))
        w3 = rng.integers(-128, 128, (Co, Ci, 3)).astype(np.int8)
        w = np.zeros((Co, Ci, 3, 3), dtype=np.int8)
        for co in range(Co):
            for ci in range(Ci):
                for k, (r, c) in enumerate(ORDER_COLUMN[pidx[co, ci]]):
                    w[co, ci, r, c] = w3[co, ci, k]
        ifm = rng.integers(-128, 128, (Ci, H, W))
        check(np.array_equal(hsa_conv3x3(ifm, w3, pidx, s), conv_ref(ifm, w, s)),
              f"six patterns Co={Co} Ci={Ci} {H}x{W} stride {s}")

    print("1c. N7: any kernel == the sum of its family's three pieces; piece passes == direct conv")
    for f, fam in enumerate(FAMILIES):
        cover = np.zeros((3, 3), dtype=int)
        for p in fam:
            for r, c in ORDER_COLUMN[p]:
                cover[r, c] += 1
        check(bool((cover == 1).all()), f"family {'AB'[f]} {fam} covers every kernel position exactly once")
    for (Co, Ci, H, W, s, G) in [(8, 6, 5, 5, 1, 4), (4, 3, 8, 8, 2, 4), (6, 5, 7, 6, 1, 1)]:
        codes = rng.integers(0, 16, (Co // G, Ci))
        w = np.zeros((Co, Ci, 3, 3), dtype=np.int8)
        for co in range(Co):
            for ci in range(Ci):
                for p in block_pieces(int(codes[co // G, ci])):
                    for r, c in ORDER_COLUMN[p]:
                        w[co, ci, r, c] = rng.integers(-128, 128)
        ifm = rng.integers(-128, 128, (Ci, H, W))
        check(np.array_equal(hsa_conv3x3_pieces(ifm, w, codes, G, s), conv_ref(ifm, w, s)),
              f"pieces Co={Co} Ci={Ci} {H}x{W} stride {s} block {G} (skip to dense)")

    print("2. 1x1 mode == direct conv")
    w = (rng.integers(-128, 128, (8, 16, 1, 1)) * (rng.random((8, 16, 1, 1)) < .5)).astype(np.int8)
    ifm = rng.integers(-128, 128, (16, 16, 16))
    check(np.array_equal(hsa_conv1x1(ifm, w, 2), conv_ref(ifm, w, 2, pad=0)), "1x1 Co=8 Ci=16 stride 2")

    print("3. Export -> load round trip (uses kaggle_runner's exporter)")
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import torch
        import kaggle_runner as kr
        from pruning.kahp import diagonal_mask, nm_mask
        tmp = tempfile.mkdtemp(prefix='golden_')
        wt = torch.randn(8, 6, 3, 3)
        mask, pidx = diagonal_mask(wt)
        wt = wt * mask
        kr.export_layer_3x3(wt, pidx, 'test.conv', tmp)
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
        from pruning.patterns import block_kernel_masks, select_pieces
        wp = torch.randn(8, 6, 3, 3)
        code = select_pieces(wp, 4, 4, 4 / 3)
        wp = wp * block_kernel_masks(code, 4)
        kr.export_layer_pieces(wp, code.repeat_interleave(4, dim=0), 'test.pieces', tmp, 4)
        Lp = load_layer(tmp, 'test.pieces')
        qp, _ = kr.quantize_to_int8(wp)
        check(np.array_equal(Lp['w'], qp.numpy()) and np.array_equal(Lp['codes'], code.numpy()),
              "N7 pieces layer: weights and block codes rebuilt exactly")
    except ImportError as e:
        print(f"  [SKIP] round trip needs torch: {e}")

    if mem_dir:
        print(f"4. Every layer in {mem_dir}")
        stems = sorted(f[:-9] for f in os.listdir(mem_dir) if f.endswith('_meta.txt'))
        for stem in stems:
            L = load_layer(mem_dir, stem)
            Co, Ci = L['shape'][:2]
            ifm = rng.integers(-128, 128, (Ci, 8, 8))
            ok = np.array_equal(run_layer(L, ifm), conv_ref(ifm, L['w'], 1, 0 if L['kind'] == '1x1' else 1))
            tag = ' (legacy row order)' if L.get('legacy_order') else ''
            check(ok, f"{stem} [{Co}x{Ci} {L['kind']}]{tag}")

    print("\nALL GOLDEN TESTS PASSED" if not fails else f"\n{len(fails)} FAILURE(S)")
    return not fails


if __name__ == '__main__':
    ok = _self_test(sys.argv[1] if len(sys.argv) > 1 else None)
    sys.exit(0 if ok else 1)
