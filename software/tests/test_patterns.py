"""
Tests for the N1 + N3 code (plan Step 2.7). They need no GPU and no CIFAR.

    cd software && python tests/test_patterns.py
"""

import importlib.util
import os
import sys
import tempfile
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SOFTWARE = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SOFTWARE))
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
from pruning.kahp import KAHP, _KAHPConvFn, check_kahp_structure, diagonal_mask
from pruning.patterns import PATTERNS, ROUTES, PatternSet, l1_share, select_l1

torch.manual_seed(0)
failures = []


def check(cond, msg):
    print(("  [PASS] " if cond else "  [FAIL] ") + msg)
    if not cond:
        failures.append(msg)


def load_baseline_kahp():
    """The unchanged reproduction code, for the regression checks."""
    path = os.path.join(ROOT, 'Implementation', 'software', 'pruning', 'kahp.py')
    spec = importlib.util.spec_from_file_location('baseline_kahp', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


base = load_baseline_kahp()

print("1. The six patterns")
check(all(torch.linalg.matrix_rank(p) == 3 for p in PATTERNS), "all six have rank 3")
check(bool((PATTERNS.sum(dim=1) == 1).all() and (PATTERNS.sum(dim=2) == 1).all()), "one weight per row and column")
check(len({tuple(p.flatten().tolist()) for p in PATTERNS}) == 6, "all six are different")
check(ROUTES[0] == (0, 1, 2), "P0 is the identity route (1x1 mode)")
check(all(hg.LS_ROUTES[k] == ROUTES[k] for k in range(6)), "golden model routes match")

print("2. Pattern sets and M_b")
check(torch.equal(PatternSet(2).bmask, base.MB), "two patterns: M_b is the paper's X shape")
check(bool((PatternSet(6).bmask == 1).all()), "six patterns: M_b is all ones")
check(PatternSet(2).bits == 1 and PatternSet([0, 1, 2, 3]).bits == 2 and PatternSet(6).bits == 3
      and PatternSet(27).bits == 5, "index bits per kernel: 1, 2, 3, 5")
check(PatternSet(2).score[0, 4] == 0 and PatternSet(6).score.sum() == 18, "only common positions leave the score")
try:
    PatternSet(4)
    check(False, "patterns=4 without a list is refused")
except ValueError:
    check(True, "patterns=4 without a list is refused")

print("3. Two patterns give today's masks, including ties")
w = torch.randn(40, 30, 3, 3)
w[0, 0] = torch.tensor([[1., 5., -1.], [7., 3., 8.], [1., 9., -1.]])       # exact tie
m_new = PatternSet(2).masks[select_l1(w, PatternSet(2))]
m_old, i_old = base.diagonal_mask(w)
check(torch.equal(m_new, m_old) and torch.equal(select_l1(w, PatternSet(2)), i_old), "same masks as diagonal_mask")
check(i_old[0, 0] == 1 and select_l1(w, PatternSet(2))[0, 0] == 1, "tie goes to the highest index")

print("4. Two-pattern training matches the baseline code exactly")


def seeded_losses(kahp_cls, steps=5):
    torch.manual_seed(7)
    model = resnet20()
    kahp_cls(model)
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    x, y = torch.randn(16, 3, 32, 32), torch.randint(0, 10, (16,))
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses, model


l_old, m_old_model = seeded_losses(base.KAHP)
l_new, m_new_model = seeded_losses(KAHP)
check(l_old == l_new, f"identical loss over 5 seeded CPU steps ({l_new[-1]:.6f})")
check(all(torch.equal(a, b) for a, b in zip(m_old_model.state_dict().values(), m_new_model.state_dict().values())),
      "identical weights after 5 steps")

print("5. Logits and the mask gradient")
model = resnet20()
keys = list(model.state_dict().keys())
kahp = KAHP(model, patterns=6, selector='learned')
check(list(model.state_dict().keys()) == keys, "state_dict keys unchanged in learned mode")
check(len(kahp.logit_parameters()) == 19 and kahp.logit_parameters()[0].shape == (16, 3, 6), "19 logit tensors [Co,Ci,6]")
model(torch.randn(8, 3, 32, 32)).sum().backward()
check(all(x.grad is not None and x.grad.abs().sum() > 0 for x in kahp.logit_parameters()), "logits receive a nonzero gradient")

xin = torch.randn(2, 3, 8, 8, dtype=torch.float64)
wb = torch.randn(4, 3, 3, 3, dtype=torch.float64)
wr = wb.clone().requires_grad_()
mk = PATTERNS[torch.randint(6, (4, 3))].to(torch.float64).requires_grad_()
target = torch.randn(2, 4, 8, 8, dtype=torch.float64)
out = _KAHPConvFn.apply(xin, wr, mk, (1, 1), (1, 1), (1, 1), 1, False)
(out * target).sum().backward()
loss_at = lambda m: (F.conv2d(xin, wb * m, None, 1, 1) * target).sum().item()
eps, m0 = 1e-6, mk.detach()
num = torch.zeros_like(m0)
for i in [(0, 0, 0, 0), (1, 2, 1, 2), (3, 1, 2, 0), (2, 0, 1, 1)]:
    mp, mn = m0.clone(), m0.clone()
    mp[i] += eps
    mn[i] -= eps
    num[i] = (loss_at(mp) - loss_at(mn)) / (2 * eps)
    check(abs(num[i] - mk.grad[i]) < 1e-5, f"grad_mask{i} matches the numerical estimate")

print("6. Sampling stays legal and ends")
model = resnet20()
kahp = KAHP(model, patterns=6, selector='learned', freeze_at=0.9)
conv = model.layer1[0].conv1
y = conv(torch.randn(1, 16, 8, 8))
sampled = conv.kahp_last_mask
check(bool(((sampled - sampled.round()).abs() < 1e-5).all()) and bool((sampled.round().sum(dim=(2, 3)) == 3).all()),
      "sampled masks keep exactly 3 weights")
kahp.set_progress(0.89)
sel = conv.kahp_sel
check(sel.noise < 0.02 and 0.1 <= sel.tau < 0.2, f"noise and temperature near their ends (noise {sel.noise:.3f}, tau {sel.tau:.3f})")
with torch.no_grad():
    sel.logits.copy_(5 * torch.randn_like(sel.logits))
kahp.set_progress(0.9)
check(kahp.frozen, "tail starts at freeze_at")
idx = sel.idx.clone()
with torch.no_grad():
    sel.logits.add_(50 * torch.randn_like(sel.logits))
    conv.train()
    conv(torch.randn(1, 16, 8, 8))
check(torch.equal(conv.kahp_sel.current(conv.weight), idx), "frozen tail ignores later logit changes")
check(conv.kahp_last_mask.requires_grad is False, "frozen tail has no mask gradient")

print("7. Selectors")
w0 = torch.randn(6, 5, 3, 3)
conv = nn.Conv2d(5, 6, 3, padding=1, bias=False)
holder = nn.Sequential(conv)
kahp = KAHP(holder, patterns=6, selector='random', seed=3)
first = conv.kahp_sel.idx.clone()
with torch.no_grad():
    conv.weight.copy_(w0)
holder(torch.randn(1, 5, 8, 8))
check(torch.equal(conv.kahp_sel.idx, first), "random: pattern never changes")

conv = nn.Conv2d(1, 1, 3, padding=1, bias=False)
holder = nn.Sequential(conv)
with torch.no_grad():
    conv.weight.zero_()
    conv.weight[0, 0, 0, 0] = conv.weight[0, 0, 1, 1] = conv.weight[0, 0, 2, 2] = 1.0      # P0, score 3
kahp = KAHP(holder, patterns=6, selector='margin', margin_delta=0.5)
check(conv.kahp_sel.idx.item() == 0, "margin: starts on the best pattern")
with torch.no_grad():
    conv.weight[0, 0, 0, 1] = 4.0                                                          # P3/P5 score 4 or 5
    conv.weight[0, 0, 0, 0] = 1.0
holder.train()
holder(torch.randn(1, 1, 8, 8))
check(conv.kahp_sel.idx.item() != 0, "margin: switches when clearly better")
with torch.no_grad():
    conv.weight.zero_()
    conv.weight[0, 0, 0, 0] = conv.weight[0, 0, 1, 1] = conv.weight[0, 0, 2, 2] = 1.0
    kept = conv.kahp_sel.idx.clone()
    conv.kahp_sel.idx = torch.zeros_like(kept)
    conv.weight[0, 0, 0, 2] = 1.2
    conv.weight[0, 0, 2, 0] = 1.2                                                          # P1 score 3.4 < 3 * 1.5
holder(torch.randn(1, 1, 8, 8))
check(conv.kahp_sel.idx.item() == 0, "margin: stays when only slightly better")

xs = torch.randn(2, 16, 8, 8)
torch.manual_seed(11)
plain = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1, bias=False))
decayed = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1, bias=False))
decayed.load_state_dict(plain.state_dict())
KAHP(plain, patterns=6, selector='l1')
KAHP(decayed, patterns=6, selector='srste', srste_lambda=0.1)
plain(xs).sum().backward()
decayed(xs).sum().backward()
expected = 0.1 * (1 - decayed[0].kahp_last_mask) * decayed[0].weight.detach()
check(torch.allclose(decayed[0].weight.grad - plain[0].weight.grad, expected, atol=1e-5),
      "srste: gradient gains the decay on dropped weights only")

model = resnet20()
try:
    KAHP(model, selector='l1', freeze_at=0.9)
    check(False, "l1 with freeze_at is refused")
except ValueError:
    check(True, "l1 with freeze_at is refused")

print("8. bp='mf' uses forward weights on both kernel sizes; 'mb' matches the paper")
for bp in ('mb', 'mf'):
    model = resnet20()
    KAHP(model, patterns=2, bp=bp)
    for label, mod, stride, pad in [("3x3", model.layer1[0].conv1, 1, 1), ("1x1", model.layer2[0].downsample[0], 2, 0)]:
        cin = mod.weight.shape[1]
        xi = torch.randn(2, cin, 8, 8, requires_grad=True)
        y = mod(xi)
        g = torch.randn_like(y)
        y.backward(g)
        with torch.no_grad():
            wbp = mod.weight * mod.kahp_bmask if label == "3x3" else mod.weight.clone()
            mf = mod.kahp_last_mask
        x2 = xi.detach().requires_grad_()
        use = wbp * mf if bp == 'mf' else wbp
        ref = torch.autograd.grad(F.conv2d(x2, use, None, stride, pad), x2, g)[0]
        check(torch.allclose(xi.grad, ref, atol=1e-5), f"bp={bp}, {label}: previous-layer gradient as defined")

print("9. Scale invariance of the logit start")
conv = nn.Conv2d(5, 6, 3, padding=1, bias=False)
kahp = KAHP(nn.Sequential(conv), patterns=6, selector='learned', logit_init='l1', logit_beta=5.0)
a = conv.kahp_sel.logits.detach().clone()
conv2 = nn.Conv2d(5, 6, 3, padding=1, bias=False)
with torch.no_grad():
    conv2.weight.copy_(conv.weight * 100)
KAHP(nn.Sequential(conv2), patterns=6, selector='learned', logit_init='l1', logit_beta=5.0)
check(torch.allclose(a, conv2.kahp_sel.logits.detach(), atol=1e-4), "same logits when all weights are scaled by 100")
check(torch.allclose(l1_share(conv.weight, PatternSet(6)).sum(dim=-1), torch.tensor(2.0), atol=1e-5),
      "the six shares add up to 2 (each position is in two patterns)")

print("10. Finalize and export for all six")
for selector in ('l1', 'learned'):
    model = resnet20()
    keys = list(model.state_dict().keys())
    kahp = KAHP(model, patterns=6, selector=selector)
    model.train()
    model(torch.randn(8, 3, 32, 32))
    want = kahp.patterns().clone()
    col, nm, pidx = kahp.finalize()
    got = torch.cat([v.flatten() for v in pidx.values()])
    check(list(model.state_dict().keys()) == keys, f"{selector}: state_dict keys unchanged after finalize")
    check(torch.equal(want, got), f"{selector}: finalize keeps the current patterns")
    check(type(model.conv1) is nn.Conv2d and not hasattr(model.conv1, 'kahp_sel'), f"{selector}: layers restored to plain Conv2d")
    check(check_kahp_structure(model, patterns=6) == [], f"{selector}: structure check accepts all six")
    if selector == 'l1':
        check(check_kahp_structure(model, patterns=2) != [], "structure check still rejects P2-P5 for two patterns")

w6 = torch.randn(12, 6, 3, 3)
codes = (torch.arange(72) % 6).view(12, 6)
w6 = w6 * PATTERNS[codes]
tmp = tempfile.mkdtemp(prefix='patterns_')
count, bits = kr.export_layer_3x3(w6, codes, 'test.conv', tmp, 6, 3)
L = hg.load_layer(tmp, 'test.conv')
q, _ = kr.quantize_to_int8(w6)
check(np.array_equal(L['w'], q.numpy()) and np.array_equal(L['pidx'], codes.numpy()), "export -> load is exact for all six")
check(count == 216 and bits == 216, "index bits count 3 per kernel")

r7 = os.path.join(ROOT, 'Implementation', 'outputs', 'R7_post_train')
if os.path.isdir(r7):
    L = hg.load_layer(r7, 'conv1')
    check(L['shape'][:2] == [16, 3] and set(np.unique(L['pidx'])) <= {0, 1}, "R7 export still loads")
    ifm = np.random.default_rng(1).integers(-128, 128, (3, 8, 8))
    check(np.array_equal(hg.run_layer(L, ifm), hg.conv_ref(ifm, L['w'], 1, 1)), "R7 conv1: HSA dataflow == direct conv")

print("11. Golden model: all six, stride 1 and 2")
rng = np.random.default_rng(5)
for s in (1, 2):
    pidx = (np.arange(48) % 6).reshape(8, 6)
    w3 = rng.integers(-128, 128, (8, 6, 3)).astype(np.int8)
    dense = np.zeros((8, 6, 3, 3), dtype=np.int8)
    for co in range(8):
        for ci in range(6):
            for k, (r, c) in enumerate(hg.ORDER_COLUMN[int(pidx[co, ci])]):
                dense[co, ci, r, c] = w3[co, ci, k]
    ifm = rng.integers(-128, 128, (6, 9, 9))
    check(np.array_equal(hg.hsa_conv3x3(ifm, w3, pidx, s), hg.conv_ref(ifm, dense, s)), f"hsa_conv3x3 == conv_ref, stride {s}")

print("12. Validation split")
kr.configure(seed=1)
a = kr.val_split_indices(50000, 5000)
kr.configure(seed=99)
torch.manual_seed(123)
b = kr.val_split_indices(50000, 5000)
kr.configure()
check(a == b, "same split for every run seed")
check(len(a[0]) == 45000 and len(a[1]) == 5000 and not set(a[0]) & set(a[1]), "45,000 / 5,000, no overlap")

print()
print("ALL TESTS PASSED" if not failures else f"{len(failures)} FAILURE(S)")
sys.exit(1 if failures else 0)
