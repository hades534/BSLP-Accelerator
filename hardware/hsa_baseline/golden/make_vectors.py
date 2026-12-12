"""
Generate RTL test vectors from the golden model (Phase 4).

Each case directory under hardware/tb/vectors/<case>/ contains ($readmemh format):
  cfg.hex  : mode_1x1, stride2, Co, Ci, H, W, Ho, Wo
  ifm.hex  : Ci*H*W int8, order (c, y, x)
  w.hex    : weight memory image  3x3: (co*Ci+ci)*3+k  (column order) | 1x1: co*Ci+ci
  p.hex    : index memory image   co*Ci+ci  (pattern bit or N:M keep bit)
  exp.hex  : Co*Ho*Wo int32 expected OFM, order (co, oy, ox)

Usage (from software):
    python golden/make_vectors.py                       # synthetic cases
    python golden/make_vectors.py ../outputs/R5_train_time   # + real ResNet-20 layers
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hsa_golden import (ORDER_COLUMN, conv_ref, hsa_conv1x1, hsa_conv3x3,
                        load_layer, read_hex_int8, write_hex)

HERE = os.path.dirname(os.path.abspath(__file__))
VEC_ROOT = os.path.normpath(os.path.join(HERE, '..', 'tb', 'vectors'))


def write_case(name, mode_1x1, stride, ifm, w_img, p_img, exp):
    Ci, H, W = ifm.shape
    Co, Ho, Wo = exp.shape
    d = os.path.join(VEC_ROOT, name)
    os.makedirs(d, exist_ok=True)
    write_hex(os.path.join(d, 'cfg.hex'), [int(mode_1x1), int(stride == 2), Co, Ci, H, W, Ho, Wo], 16)
    write_hex(os.path.join(d, 'ifm.hex'), ifm, 8)
    write_hex(os.path.join(d, 'w.hex'), w_img, 8)
    write_hex(os.path.join(d, 'p.hex'), p_img, 4)
    write_hex(os.path.join(d, 'exp.hex'), exp, 32)
    nz = int(np.count_nonzero(exp))
    print(f"  {name:28s} {'1x1' if mode_1x1 else '3x3'} s{stride} Co={Co:<3d} Ci={Ci:<3d} "
          f"{H}x{W} -> {Ho}x{Wo}  ({nz}/{exp.size} nonzero outputs)")


def case_3x3(name, w3, pidx, ifm, stride):
    Co, Ci, _ = w3.shape
    w = np.zeros((Co, Ci, 3, 3), dtype=np.int64)
    for co in range(Co):
        for ci in range(Ci):
            for k, (r, c) in enumerate(ORDER_COLUMN[int(pidx[co, ci])]):
                w[co, ci, r, c] = w3[co, ci, k]
    exp = hsa_conv3x3(ifm, w3, pidx, stride, 1)
    assert np.array_equal(exp, conv_ref(ifm, w, stride, 1)), name
    write_case(name, False, stride, ifm, w3.flatten(), pidx.flatten(), exp)


def case_1x1(name, w, keep, ifm, stride):
    """w: [Co, Ci] int8 (0 where pruned), keep: [Co, Ci] N:M bits."""
    w4 = w[:, :, None, None]
    exp = hsa_conv1x1(ifm, w4, stride)
    assert np.array_equal(exp, conv_ref(ifm, w4, stride, 0)), name
    write_case(name, True, stride, ifm, w.flatten(), keep.astype(int).flatten(), exp)


def nm_keep(rng, Co, Ci, N=2, M=4):
    keep = np.zeros((Co, Ci), dtype=bool)
    for co in range(Co):
        for g in range(0, Ci, M):
            idx = rng.choice(np.arange(g, min(g + M, Ci)), size=min(N, min(g + M, Ci) - g), replace=False)
            keep[co, idx] = True
    return keep


def synthetic(rng):
    r8 = lambda *s: rng.integers(-128, 128, s)
    for name, Co, Ci, H, W, s in [('t0_tiny_3x3', 4, 4, 4, 4, 1),
                                  ('t1_odd_3x3', 6, 5, 7, 6, 1),
                                  ('t2_stride2_3x3', 8, 8, 8, 8, 2),
                                  ('t3_multitile_3x3', 9, 11, 6, 9, 1)]:
        case_3x3(name, r8(Co, Ci, 3), rng.integers(0, 2, (Co, Ci)), r8(Ci, H, W), s)
    for name, Co, Ci, H, W, s in [('t4_1x1_s2', 8, 16, 8, 8, 2),
                                  ('t5_1x1_odd', 5, 7, 5, 6, 1),
                                  ('t6_1x1_multitile', 9, 30, 4, 5, 1)]:
        keep = nm_keep(rng, Co, Ci)
        case_1x1(name, r8(Co, Ci) * keep, keep, r8(Ci, H, W), s)


def real_layers(rng, mem_dir):
    """Real ResNet-20 layers from a Kaggle export (weights exactly as exported)."""
    act = read_hex_int8(os.path.join(mem_dir, 'sample_activations.mem')).astype(np.int64).reshape(3, 32, 32)
    L = load_layer(mem_dir, 'conv1')
    assert not L.get('legacy_order'), "use an export with weight_order: column"
    case_3x3('r0_conv1', L['w3'].astype(np.int64), L['pidx'], act, 1)
    L = load_layer(mem_dir, 'layer2.0.conv1')                       # 16 -> 32, stride 2
    case_3x3('r1_layer2_0_conv1_s2', L['w3'].astype(np.int64), L['pidx'],
             rng.integers(0, 128, (16, 32, 32)), 2)
    L = load_layer(mem_dir, 'layer3.0.downsample.0')                # 1x1, 32 -> 64, stride 2
    case_1x1('r2_layer3_0_downsample_s2', L['w'][:, :, 0, 0].astype(np.int64), L['keep'],
             rng.integers(0, 128, (32, 16, 16)), 2)


if __name__ == '__main__':
    rng = np.random.default_rng(2026)
    print(f"Writing vectors to {VEC_ROOT}")
    synthetic(rng)
    if len(sys.argv) > 1:
        real_layers(rng, sys.argv[1])
