"""
Generate RTL test vectors for the N1 + N6 only hardware (hardware/pp_bsr) from the golden model.

N1 + N6 has one six-route Line Switch per input lane, shared by the NL output lines of a tile, and no job
expander: every block keeps exactly one pattern. 3x3 cases use one pattern code (0-5) per (block of B output
channels, input channel). B must be a multiple of the core's NL; B = 8 runs at NL = 4 and 8.

Each case directory under hardware/pp_bsr/tb/vectors/<case>/ contains ($readmemh format):
  cfg.hex  : mode_1x1, stride2, Co, Ci, H, W, Ho, Wo, B   (B = 0 for 1x1)
  ifm.hex  : Ci*H*W int8, order (c, y, x)
  w.hex    : weight memory image  3x3: (co*Ci+ci)*3+k  (column order, as HSA) | 1x1: co*Ci+ci
  p.hex    : keep-bit memory image  co*Ci+ci  (1x1 N:M keep bits; zeros for 3x3)
  c.hex    : pattern codes  (co/B)*Ci + ci  (3x3; a single 0 for 1x1)
  exp.hex  : Co*Ho*Wo int32 expected OFM, order (co, oy, ox)

Usage (from software):
    python golden/make_vectors_n6.py                    # synthetic cases
    python golden/make_vectors_n6.py <N1 + N6 export>   # + real ResNet-20 layers (pilot S_6_shared: block 4)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hsa_golden import (ORDER_COLUMN, block_pieces, conv_ref, hsa_conv1x1, hsa_conv3x3,
                        load_layer, read_hex_int8, write_hex)

HERE = os.path.dirname(os.path.abspath(__file__))
VEC_ROOT = os.path.normpath(os.path.join(HERE, '..', '..', 'hardware', 'pp_bsr', 'tb', 'vectors'))


def write_case(name, mode_1x1, stride, ifm, w_img, p_img, c_img, B, exp):
    Ci, H, W = ifm.shape
    Co, Ho, Wo = exp.shape
    d = os.path.join(VEC_ROOT, name)
    os.makedirs(d, exist_ok=True)
    write_hex(os.path.join(d, 'cfg.hex'), [int(mode_1x1), int(stride == 2), Co, Ci, H, W, Ho, Wo, B], 16)
    write_hex(os.path.join(d, 'ifm.hex'), ifm, 8)
    write_hex(os.path.join(d, 'w.hex'), w_img, 8)
    write_hex(os.path.join(d, 'p.hex'), p_img, 4)
    write_hex(os.path.join(d, 'c.hex'), c_img, 4)
    write_hex(os.path.join(d, 'exp.hex'), exp, 32)
    nz = int(np.count_nonzero(exp))
    print(f"  {name:28s} {'1x1' if mode_1x1 else '3x3'} s{stride} Co={Co:<3d} Ci={Ci:<3d} "
          f"{H}x{W} -> {Ho}x{Wo}  B={B}  ({nz}/{exp.size} nonzero outputs)")


def case_3x3(name, w3, codes, B, ifm, stride):
    """w3 [Co,Ci,3] column-order weights, codes [ceil(Co/B), Ci] pattern codes 0-5 shared per block."""
    Co, Ci, _ = w3.shape
    pidx = np.repeat(codes, B, axis=0)[:Co]
    w = np.zeros((Co, Ci, 3, 3), dtype=np.int64)
    for co in range(Co):
        for ci in range(Ci):
            for k, (r, c) in enumerate(ORDER_COLUMN[int(pidx[co, ci])]):
                w[co, ci, r, c] = w3[co, ci, k]
    exp = hsa_conv3x3(ifm, w3, pidx, stride, 1)
    assert np.array_equal(exp, conv_ref(ifm, w, stride, 1)), name
    write_case(name, False, stride, ifm, w3.flatten(), np.zeros(Co * Ci, dtype=int), codes.flatten(), B, exp)


def case_1x1(name, w, keep, ifm, stride):
    w4 = w[:, :, None, None]
    exp = hsa_conv1x1(ifm, w4, stride)
    assert np.array_equal(exp, conv_ref(ifm, w4, stride, 0)), name
    write_case(name, True, stride, ifm, w.flatten(), keep.astype(int).flatten(), [0], 0, exp)


def nm_keep(rng, Co, Ci, N=2, M=4):
    keep = np.zeros((Co, Ci), dtype=bool)
    for co in range(Co):
        for g in range(0, Ci, M):
            idx = rng.choice(np.arange(g, min(g + M, Ci)), size=min(N, min(g + M, Ci) - g), replace=False)
            keep[co, idx] = True
    return keep


def synthetic(rng):
    """n0-n3: the shapes of the reproduction's t0-t3 (cycle counts must match it), B = 8. n4: every code on the
    padding border. n5: B = 4 (NL = 4 only). n6-n8: the reproduction's 1x1 shapes."""
    r8 = lambda *s: rng.integers(-128, 128, s)
    blocks = lambda Co, Ci, B: rng.integers(0, 6, (-(-Co // B), Ci))
    for name, Co, Ci, H, W, s in [('n0_tiny_3x3', 4, 4, 4, 4, 1),
                                  ('n1_odd_3x3', 6, 5, 7, 6, 1),
                                  ('n2_stride2_3x3', 8, 8, 8, 8, 2),
                                  ('n3_multitile_3x3', 9, 11, 6, 9, 1)]:
        case_3x3(name, r8(Co, Ci, 3), blocks(Co, Ci, 8), 8, r8(Ci, H, W), s)
    Co, Ci, H, W = 16, 6, 5, 5
    ifm = rng.integers(-5, 6, (Ci, H, W))
    ifm[:, [0, -1], :] = 127
    ifm[:, :, [0, -1]] = -128
    case_3x3('n4_codes_padding', r8(Co, Ci, 3), (np.arange(2 * Ci) % 6).reshape(2, Ci), 8, ifm, 1)
    case_3x3('n5_block4_multitile', r8(12, 9, 3), blocks(12, 9, 4), 4, r8(9, 6, 7), 1)
    for name, Co, Ci, H, W, s in [('n6_1x1_s2', 8, 16, 8, 8, 2),
                                  ('n7_1x1_odd', 5, 7, 5, 6, 1),
                                  ('n8_1x1_multitile', 9, 30, 4, 5, 1)]:
        keep = nm_keep(rng, Co, Ci)
        case_1x1(name, r8(Co, Ci) * keep, keep, r8(Ci, H, W), s)


def real_layers(rng, mem_dir):
    """Real layers from a pieces export with one piece per block (pilot S_6_shared, block 4: NL = 4 only)."""
    act = read_hex_int8(os.path.join(mem_dir, 'sample_activations.mem')).astype(np.int64).reshape(3, 32, 32)
    for name, layer, ifm, s in [('m0_conv1', 'conv1', act, 1),
                                ('m1_layer2_0_conv1_s2', 'layer2.0.conv1', rng.integers(0, 128, (16, 32, 32)), 2)]:
        L = load_layer(mem_dir, layer)
        pieces = [[block_pieces(int(c)) for c in row] for row in L['codes']]
        assert all(len(p) == 1 for row in pieces for p in row), "N1 + N6 needs exactly one piece per block"
        codes = np.array([[p[0] for p in row] for row in pieces], dtype=np.int64)
        B = L['block_size']
        pidx = np.repeat(codes, B, axis=0)
        w3 = np.stack([np.stack([[L['w'][co, ci, r, c] for r, c in ORDER_COLUMN[int(pidx[co, ci])]]
                                 for ci in range(L['shape'][1])]) for co in range(L['shape'][0])])
        case_3x3(name, w3.astype(np.int64), codes, B, ifm, s)
    L = load_layer(mem_dir, 'layer3.0.downsample.0')
    case_1x1('m2_layer3_0_downsample_s2', L['w'][:, :, 0, 0].astype(np.int64), L['keep'],
             rng.integers(0, 128, (32, 16, 16)), 2)


if __name__ == '__main__':
    rng = np.random.default_rng(2028)
    print(f"Writing vectors to {VEC_ROOT}")
    synthetic(rng)
    if len(sys.argv) > 1:
        real_layers(rng, sys.argv[1])
