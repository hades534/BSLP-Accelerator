"""
Tests for N7 pieces (NOVELTY_PLAN_README.md, Phase R1). They need no GPU and no CIFAR.

    cd software && python tests/test_pieces.py
"""

import itertools
import os
import sys
import tempfile
import types

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SOFTWARE = os.path.dirname(HERE)
sys.path.insert(0, SOFTWARE)
sys.path.insert(0, os.path.join(SOFTWARE, 'golden'))

try:
    import torchvision  # noqa: F401
except ImportError:                  # these tests never load data, so a stub is enough
    sys.modules['torchvision'] = types.ModuleType('torchvision')
    sys.modules['torchvision.transforms'] = types.ModuleType('torchvision.transforms')
    sys.modules['torchvision'].transforms = sys.modules['torchvision.transforms']

import hsa_golden as hg
import kaggle_runner as kr
from models.resnet20 import resnet20
from pruning.kahp import PIECE_COUNT, KAHP, check_pieces_structure, n8_index_bits
from pruning.patterns import (BLOCK_MASKS, FAMILIES, PATTERNS, PIECE_MASKS, PatternSet, block_kernel_masks,
                              block_pieces, select_l1, select_nested, select_pieces)

torch.manual_seed(0)
failures = []


def check(cond, msg):
    print(("  [PASS] " if cond else "  [FAIL] ") + msg)
    if not cond:
        failures.append(msg)


print("1. Families and block codes")
check(all(torch.equal(PIECE_MASKS[f].sum(0), torch.ones(3, 3)) for f in range(2)),
      "each family's three pieces cover the kernel exactly once")
check(sorted(sum(FAMILIES, ())) == list(range(6)), "the two families are exactly the six patterns")
check(all(torch.equal(PIECE_MASKS[f, c], PATTERNS[FAMILIES[f][c]]) for f in range(2) for c in range(3)),
      "pieces are the N1 patterns")
check(all(BLOCK_MASKS[c].sum() == 3 * PIECE_COUNT[c] for c in range(16)), "block code c keeps 3 weights per piece")
check(torch.equal(BLOCK_MASKS[0], torch.zeros(3, 3)) and torch.equal(BLOCK_MASKS[7], torch.ones(3, 3)),
      "code 0 = skip, code 7 = dense")
check(all(torch.equal(BLOCK_MASKS[c], sum((PATTERNS[p] for p in block_pieces(c)), torch.zeros(3, 3)))
          for c in range(16)), "block_pieces matches BLOCK_MASKS")
check(hg.FAMILIES == FAMILIES and all(hg.block_pieces(c) == block_pieces(c) for c in range(16)),
      "golden model uses the same codes")

print("2. Budgets per lane")
for (Co, Ci, G, budget, mx) in [(16, 3, 4, 1.0, 3), (16, 16, 4, 1.0, 3), (32, 16, 4, 4 / 3, 3),
                                (64, 64, 4, 2 / 3, 3), (16, 16, 1, 1.0, 1), (32, 32, 4, 1.0, 2)]:
    w = torch.randn(Co, Ci, 3, 3)
    code = select_pieces(w, G, 4, budget, mx)
    n = PIECE_COUNT[code]
    ok = code.shape == (Co // G, Ci) and int(n.max()) <= mx
    for lane in range(4):
        ch = list(range(lane, Ci, 4))
        ok &= not ch or bool((n[:, ch].sum(1) == round(budget * len(ch))).all())
    canon = bool(((code != 8) & (code != 15)).all())
    check(ok and canon, f"Co={Co} Ci={Ci} block {G} budget {budget:.2f} max {mx}: lane budgets met, codes canonical")

print("3. The selection keeps the most l1 (brute force, one lane)")
for trial in range(20):
    w = torch.randn(4, 3, 3, 3)
    code = select_pieces(w, 4, 1, budget=1.0)                 # 3 blocks, 3 pieces in total
    a = w.abs().sum(0)                                          # [3,3,3] block scores (G = 4)
    got = sum(float((a[ci] * BLOCK_MASKS[int(code[0, ci])]).sum()) for ci in range(3))
    best = max(sum(float((a[ci] * BLOCK_MASKS[c[ci]]).sum()) for ci in range(3))
               for c in itertools.product(range(16), repeat=3) if sum(int(PIECE_COUNT[x]) for x in c) == 3)
    if abs(got - best) > 1e-4:
        break
check(abs(got - best) <= 1e-4, "greedy equals the best of all allocations in 20 random trials")

print("4. One piece per kernel is exactly N1 (six patterns, own pattern per kernel)")
w = torch.randn(32, 16, 3, 3)
code = select_pieces(w, 1, 4, 1.0, max_pieces=1)
pset = PatternSet(6)
check(torch.equal(block_kernel_masks(code, 1), pset.masks[select_l1(w, pset)]), "same masks as select_l1")


def seeded_losses(**kw):
    torch.manual_seed(7)
    model = resnet20()
    kahp = KAHP(model, patterns=6, bp='mf', freeze_at=0.5, **kw)
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    x, y = torch.randn(16, 3, 32, 32), torch.randint(0, 10, (16,))
    losses = []
    for step in range(6):
        kahp.set_progress(step / 6)
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses, model, kahp


l_n1, m_n1, _ = seeded_losses(selector='frozen')
l_p, m_p, _ = seeded_losses(selector='pieces', block_size=1, max_pieces=1)
check(l_n1 == l_p, f"identical loss over 6 seeded CPU steps, frozen from step 3 ({l_p[-1]:.6f})")
check(all(torch.equal(a, b) for a, b in zip(m_n1.state_dict().values(), m_p.state_dict().values())),
      "identical weights after 6 steps")

print("5. Training, freezing and finalize")
losses, model, kahp = seeded_losses(selector='pieces', piece_budget=4 / 3)
check(all(np.isfinite(losses)), "pieces training runs (block 4, budget 4/3)")
check(all(m.kahp_sel.frozen for m in kahp.layers.values() if m.kahp_kind == '3x3'), "frozen at freeze_at")
usage = kahp.pattern_usage()
check(sum(usage) == 29744 and usage[2] > 0, f"kernels with 0/1/2/3 pieces: {usage}")
mean_pieces = kahp.pattern_stats()[0]
check(1.2 < mean_pieces < 1.34, f"mean pieces per kernel {mean_pieces:.3f} near the budget (rounded per lane)")
_, _, idx = kahp.finalize()
check(check_pieces_structure(model, idx, 4, 4, 4 / 3) == [], "structure check passes")
check(type(model.conv1) is nn.Conv2d, "plain Conv2d restored")
bad = dict(idx)
bad['conv1'] = bad['conv1'].clone()
bad['conv1'][0, 0] = (bad['conv1'][0, 0] + 1) % 7 + 1
check(check_pieces_structure(model, bad, 4, 4, 4 / 3) != [], "structure check catches a block with mixed codes")
try:
    KAHP(resnet20(), patterns=2, selector='pieces')
    check(False, "pieces with two patterns is refused")
except ValueError:
    check(True, "pieces with two patterns is refused")

print("6. Export -> golden model")
tmp = tempfile.mkdtemp(prefix='pieces_')
total_bits = 0
for name, m in model.named_modules():
    if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3):
        _, bits = kr.export_layer_pieces(m.weight.data, idx[name], name, tmp, 4)
        total_bits += bits
check(total_bits == 29744, "index: 4 bits per block of 4 = 1 bit per kernel (29,744 bits, as HSA)")
rng = np.random.default_rng(1)
for name in ('conv1', 'layer2.0.conv1', 'layer3.2.conv2'):
    L = hg.load_layer(tmp, name)
    q, _ = kr.quantize_to_int8(dict(model.named_modules())[name].weight.data)
    ifm = rng.integers(-128, 128, (L['shape'][1], 8, 8))
    for s in (1, 2):
        same = np.array_equal(hg.run_layer(L, ifm, s), hg.conv_ref(ifm, L['w'], s))
        check(np.array_equal(L['w'], q.numpy()) and same, f"{name} stride {s}: weights rebuilt, piece passes == conv")

print("7. N8: nested budgets")
budgets = (2 / 3, 1.0, 4 / 3)
for (Co, Ci) in [(16, 3), (16, 16), (64, 64), (32, 16)]:
    w = torch.randn(Co, Ci, 3, 3)
    codes = select_nested(w, 4, 4, budgets)
    nested = all(bool(((BLOCK_MASKS[codes[i]] * (1 - BLOCK_MASKS[codes[i + 1]])).sum() == 0)) for i in range(2))
    ok = True
    for i, b in enumerate(budgets):
        n = PIECE_COUNT[codes[i]]
        for lane in range(4):
            ch = list(range(lane, Ci, 4))
            ok &= not ch or bool((n[:, ch].sum(1) == round(b * len(ch))).all())
    one_family = bool(((codes[0] >> 3 == codes[2] >> 3) | ((codes[0] & 7) == 0) | ((codes[2] & 7) == 7)).all())
    check(nested and ok and one_family, f"Co={Co} Ci={Ci}: every budget met, each a prefix of the next, one family")
w = torch.randn(64, 64, 3, 3)
kept = lambda c: float((w.abs() * block_kernel_masks(c, 4)).sum())
n8, n7 = select_nested(w, 4, 4, budgets), [select_pieces(w, 4, 4, b) for b in budgets]
ratios = [kept(n8[i]) / kept(n7[i]) for i in range(3)]
check(all(r > 0.97 for r in ratios) and ratios[2] > 0.999,
      f"nesting costs little l1 against separate N7 choices: {', '.join(f'{r:.4f}' for r in ratios)}")

torch.manual_seed(3)
model = resnet20()
kahp = KAHP(model, patterns=6, selector='nested', bp='mf', freeze_at=0.5, piece_budgets=budgets)
opt = torch.optim.Adam(model.parameters(), lr=0.001)
x, y = torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,))
for step in range(4):
    kahp.set_progress(step / 4)
    kahp.new_step(step)
    opt.zero_grad()
    for i in range(3):
        kahp.set_level(i)
        (nn.functional.cross_entropy(model(x), y) / 3).backward()
    opt.step()
kahp.new_step(None)
kahp.set_level(0)
low = kahp.pattern_stats()[0]
kahp.set_level(2)
high = kahp.pattern_stats()[0]
check(0.6 < low < 0.7 and 1.25 < high < 1.4, f"mean pieces at 2/3 and 4/3: {low:.3f}, {high:.3f}")
_, _, idx = kahp.finalize()
lc = kahp.level_codes
check(set(lc) == set(idx) and lc['conv1'].shape == (3, 16, 3) and torch.equal(lc['conv1'][-1], idx['conv1']),
      "finalize keeps the codes of every budget; the model is the largest budget")
check(check_pieces_structure(model, idx, 4, 4, 4 / 3) == [], "structure check passes at the largest budget")
bits = n8_index_bits(lc, 4, 4, budgets)
fam_subsets = lambda f: [frozenset(c) for r in range(4) for c in itertools.combinations(FAMILIES[f], r)]
chains = {(a, b, c) for f in range(2) for a in fam_subsets(f) for b in fam_subsets(f) for c in fam_subsets(f)
          if a <= b <= c}
check(len(chains) == 127 and bits['a_bits_per_block'] == 7 and bits['a'] == 29744 // 4 * 7,
      f"format (a): 127 nested states = 7 bits per block of 4; format (b): {bits['b']:,} bits")

print("\nALL PIECES TESTS PASSED" if not failures else f"\n{len(failures)} FAILURE(S)")
sys.exit(1 if failures else 0)
