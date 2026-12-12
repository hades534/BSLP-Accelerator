"""
Generate RTL test vectors for the N7 hardware (hardware/lsp) from the golden model.

Every 3x3 case uses 4-bit BLOCK codes (pruning/patterns.py): one per (block of B output
channels, input channel), naming a family and which of its three pieces are kept. One piece per
block is N1 + N6. B must be a multiple of the core's NL; the default B = 8 runs at NL = 4 and 8.

The core runs a tile of NL output channels as passes. In each pass, lane g (channels g, g+NG, ...)
runs the next job of its list: the tile's pieces on that lane, in channel order and, within a
block, in bit order. The weight memory holds the pieces' weights in that pass order, so the image
depends on NL: w4.hex and w8.hex (pass_image below mirrors the job expander in hsa_top.sv).

Each case directory under hardware/lsp/tb/vectors/<case>/ contains ($readmemh format):
  cfg.hex  : mode_1x1, stride2, Co, Ci, H, W, Ho, Wo, B, words in w4.hex, words in w8.hex   (B = 0 for 1x1)
  ifm.hex  : Ci*H*W int8, order (c, y, x)
  w4.hex   : weight memory image for NL = 4   3x3: ((q*NL + l)*NG + g)*3 + k | 1x1: co*Ci+ci
  w8.hex   : the same for NL = 8
  p.hex    : keep-bit memory image  co*Ci+ci  (1x1 N:M keep bits; zeros for 3x3)
  c.hex    : block codes  (co/B)*Ci + ci  (3x3; a single 0 for 1x1)
  exp.hex  : Co*Ho*Wo int32 expected OFM, order (co, oy, ox)

Usage (from software):
    python golden/make_vectors.py                                   # synthetic cases
    python golden/make_vectors.py <N1+N6 export> [<N7 export>]      # + real ResNet-20 layers
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hsa_golden import (FAMILIES, ORDER_COLUMN, block_pieces, conv_ref, hsa_conv1x1, hsa_conv3x3_pieces,
                        load_layer, read_hex_int8, write_hex)

HERE = os.path.dirname(os.path.abspath(__file__))
VEC_ROOT = os.path.normpath(os.path.join(HERE, '..', '..', 'hardware', 'lsp', 'tb', 'vectors'))
NG = 4


def pattern_to_block_code(p):
    """Block code holding exactly the one piece P<p> (N1 + N6)."""
    f = 0 if p in FAMILIES[0] else 1
    return f * 8 + (1 << FAMILIES[f].index(p))


def pass_image(w, codes, B, NL):
    """Weight memory image in pass order for a core with NL lines (see the module docstring)."""
    Co, Ci = w.shape[:2]
    img = []
    for t in range(-(-Co // NL)):
        jobs = [[(c, r) for c in range(g, Ci, NG) for r in block_pieces(int(codes[(t * NL) // B, c]))]
                for g in range(NG)]
        for p in range(max(1, max(len(j) for j in jobs))):
            for l in range(NL):
                co = t * NL + l
                for g in range(NG):
                    for k in range(3):
                        if co < Co and p < len(jobs[g]):
                            c, r = jobs[g][p]
                            row, col = ORDER_COLUMN[r][k]
                            img.append(int(w[co, c, row, col]))
                        else:
                            img.append(0)
    return np.array(img, dtype=np.int64)


def write_case(name, mode_1x1, stride, ifm, w4, w8, p_img, c_img, B, exp):
    Ci, H, W = ifm.shape
    Co, Ho, Wo = exp.shape
    d = os.path.join(VEC_ROOT, name)
    os.makedirs(d, exist_ok=True)
    write_hex(os.path.join(d, 'cfg.hex'), [int(mode_1x1), int(stride == 2), Co, Ci, H, W, Ho, Wo, B,
                                           len(w4), len(w8)], 16)
    write_hex(os.path.join(d, 'ifm.hex'), ifm, 8)
    write_hex(os.path.join(d, 'w4.hex'), w4, 8)
    write_hex(os.path.join(d, 'w8.hex'), w8, 8)
    write_hex(os.path.join(d, 'p.hex'), p_img, 4)
    write_hex(os.path.join(d, 'c.hex'), c_img, 4)
    write_hex(os.path.join(d, 'exp.hex'), exp, 32)
    nz = int(np.count_nonzero(exp))
    print(f"  {name:28s} {'1x1' if mode_1x1 else '3x3'} s{stride} Co={Co:<3d} Ci={Ci:<3d} "
          f"{H}x{W} -> {Ho}x{Wo}  B={B}  ({nz}/{exp.size} nonzero outputs)")


def case_3x3(name, w, codes, B, ifm, stride):
    """w [Co,Ci,3,3] int8 kernels inside their block's pieces; codes [ceil(Co/B), Ci] block codes 0-15."""
    Co, Ci = w.shape[:2]
    exp = hsa_conv3x3_pieces(ifm, w, codes, B, stride)
    assert np.array_equal(exp, conv_ref(ifm, w, stride, 1)), name
    write_case(name, False, stride, ifm, pass_image(w, codes, B, 4), pass_image(w, codes, B, 8),
               np.zeros(Co * Ci, dtype=int), codes.flatten(), B, exp)


def random_kernels(rng, codes, B, Co, Ci):
    """Random int8 kernels with weights exactly on each block's pieces."""
    w = np.zeros((Co, Ci, 3, 3), dtype=np.int64)
    for co in range(Co):
        for ci in range(Ci):
            for p in block_pieces(int(codes[co // B, ci])):
                for r, c in ORDER_COLUMN[p]:
                    w[co, ci, r, c] = rng.integers(-128, 128)
    return w


def case_1x1(name, w, keep, ifm, stride):
    """w: [Co, Ci] int8 (0 where pruned), keep: [Co, Ci] N:M bits."""
    w4 = w[:, :, None, None]
    exp = hsa_conv1x1(ifm, w4, stride)
    assert np.array_equal(exp, conv_ref(ifm, w4, stride, 0)), name
    write_case(name, True, stride, ifm, w.flatten(), w.flatten(), keep.astype(int).flatten(), [0], 0, exp)


def nm_keep(rng, Co, Ci, N=2, M=4):
    keep = np.zeros((Co, Ci), dtype=bool)
    for co in range(Co):
        for g in range(0, Ci, M):
            idx = rng.choice(np.arange(g, min(g + M, Ci)), size=min(N, min(g + M, Ci) - g), replace=False)
            keep[co, idx] = True
    return keep


def synthetic(rng):
    """
    n0-n3: the shapes of the reproduction's t0-t3, one piece per block (N1 + N6), B = 8.
    n4: every pattern on the padding border. n5: B = 4, the pilots' block size (NL = 4 only).
    p0-p2: N7, 0-3 pieces per block: random codes; stride 2; a tile that skips everything next to
    a dense tile. n6-n8: the reproduction's 1x1 shapes.
    """
    r8 = lambda *s: rng.integers(-128, 128, s)
    one_piece = lambda Co, Ci, B: np.vectorize(pattern_to_block_code)(rng.integers(0, 6, (-(-Co // B), Ci)))
    for name, Co, Ci, H, W, s in [('n0_tiny_3x3', 4, 4, 4, 4, 1),
                                  ('n1_odd_3x3', 6, 5, 7, 6, 1),
                                  ('n2_stride2_3x3', 8, 8, 8, 8, 2),
                                  ('n3_multitile_3x3', 9, 11, 6, 9, 1)]:
        codes = one_piece(Co, Ci, 8)
        case_3x3(name, random_kernels(rng, codes, 8, Co, Ci), codes, 8, r8(Ci, H, W), s)
    Co, Ci, H, W = 16, 6, 5, 5                        # padding edges: every pattern, largest values on the border
    ifm = rng.integers(-5, 6, (Ci, H, W))
    ifm[:, [0, -1], :] = 127
    ifm[:, :, [0, -1]] = -128
    codes = np.vectorize(pattern_to_block_code)((np.arange(2 * Ci) % 6).reshape(2, Ci))
    case_3x3('n4_codes_padding', random_kernels(rng, codes, 8, Co, Ci), codes, 8, ifm, 1)
    codes = one_piece(12, 9, 4)
    case_3x3('n5_block4_multitile', random_kernels(rng, codes, 4, 12, 9), codes, 4, r8(9, 6, 7), 1)

    codes = rng.integers(0, 16, (1, 9))
    case_3x3('p0_pieces_random', random_kernels(rng, codes, 8, 8, 9), codes, 8, r8(9, 6, 7), 1)
    codes = rng.integers(0, 16, (2, 7))
    case_3x3('p1_pieces_stride2', random_kernels(rng, codes, 8, 16, 7), codes, 8, r8(7, 8, 9), 2)
    codes = np.array([[0] * 5, [7, 15, 7, 0, 7]])     # tile 0 skips every block; tile 1 mostly dense
    case_3x3('p2_skip_and_dense', random_kernels(rng, codes, 8, 16, 5), codes, 8, r8(5, 6, 6), 1)

    for name, Co, Ci, H, W, s in [('n6_1x1_s2', 8, 16, 8, 8, 2),
                                  ('n7_1x1_odd', 5, 7, 5, 6, 1),
                                  ('n8_1x1_multitile', 9, 30, 4, 5, 1)]:
        keep = nm_keep(rng, Co, Ci)
        case_1x1(name, r8(Co, Ci) * keep, keep, r8(Ci, H, W), s)


def real_layers(rng, mem_dir, prefix):
    """Real ResNet-20 layers from a pieces export (the pilots: block 4, so NL = 4 only)."""
    act = read_hex_int8(os.path.join(mem_dir, 'sample_activations.mem')).astype(np.int64).reshape(3, 32, 32)
    for name, layer, ifm, s in [('0_conv1', 'conv1', act, 1),
                                ('1_layer2_0_conv1_s2', 'layer2.0.conv1', rng.integers(0, 128, (16, 32, 32)), 2)]:
        L = load_layer(mem_dir, layer)
        assert L['kind'] == 'pieces', f"{layer}: expected a pieces export"
        case_3x3(prefix + name, L['w'].astype(np.int64), L['codes'], L['block_size'], ifm, s)
    if prefix == 'm':
        L = load_layer(mem_dir, 'layer3.0.downsample.0')            # 1x1, 32 -> 64, stride 2
        case_1x1('m2_layer3_0_downsample_s2', L['w'][:, :, 0, 0].astype(np.int64), L['keep'],
                 rng.integers(0, 128, (32, 16, 16)), 2)


if __name__ == '__main__':
    rng = np.random.default_rng(2028)
    print(f"Writing vectors to {VEC_ROOT}")
    synthetic(rng)
    for mem_dir, prefix in zip(sys.argv[1:3], ('m', 'k')):            # m: N1 + N6, k: N7
        real_layers(rng, mem_dir, prefix)
