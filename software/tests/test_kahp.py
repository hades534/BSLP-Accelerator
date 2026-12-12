"""
Local sanity tests for software/pruning/kahp.py. They need no GPU and no CIFAR.

    cd software && python tests/test_kahp.py
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.resnet20 import resnet20
from pruning.kahp import KAHP, P0, P1, diagonal_mask, nm_mask, check_kahp_structure

torch.manual_seed(0)
failures = []


def check(cond, msg):
    print(("  [PASS] " if cond else "  [FAIL] ") + msg)
    if not cond:
        failures.append(msg)


print("1. Eq. 4 pattern selection")
w = torch.zeros(1, 2, 3, 3)
w[0, 0, 0, 0], w[0, 0, 2, 2] = 3.0, 1.0       # P0 corners: 4 > 2
w[0, 0, 0, 2], w[0, 0, 2, 0] = 1.0, 1.0
w[0, 1, 0, 0], w[0, 1, 2, 2] = 1.0, 1.0       # tie 2 == 2 -> P1 (strict '>')
w[0, 1, 0, 2], w[0, 1, 2, 0] = -1.0, 1.0
m, idx = diagonal_mask(w)
check(torch.equal(m[0, 0], P0) and idx[0, 0] == 0, "larger main-diagonal corners -> P0")
check(torch.equal(m[0, 1], P1) and idx[0, 1] == 1, "tie -> P1 (Eq. 4 uses strict '>')")

print("2. N:M mask (2:4)")
w1 = torch.tensor([[0.1, -0.9, 0.5, 0.2, 0.3, 0.0, -0.7, 0.8]]).view(1, 8, 1, 1)
mk = nm_mask(w1).view(-1)
check(mk.tolist() == [0, 1, 1, 0, 0, 0, 1, 1], "keeps top-2 |w| of each group of 4")

print("3. Install on ResNet-20")
model = resnet20()
keys_before = list(model.state_dict().keys())
kahp = KAHP(model)
check(list(model.state_dict().keys()) == keys_before, "state_dict keys unchanged")
n3 = sum(1 for m in kahp.layers.values() if m.kahp_kind == '3x3')
n1 = sum(1 for m in kahp.layers.values() if m.kahp_kind == '1x1')
check((n3, n1) == (19, 2), f"19 3x3 + 2 1x1 layers converted (got {n3}+{n1})")
edges = [(0, 1), (1, 0), (1, 2), (2, 1)]
conv = model.layer1[0].conv1
check(all(bool((conv.weight[:, :, r, c] == 0).all()) for r, c in edges), "M_b zeroes edge weights at install")

print("4. Forward uses the masked weight; gradients follow STE + M_b")
x = torch.randn(4, 3, 32, 32)
y = model(x)
y.sum().backward()
g = conv.weight.grad
check(all(bool((g[:, :, r, c] == 0).all()) for r, c in edges), "edge-weight gradients are exactly 0 (backward mask)")
_, pidx = diagonal_mask(conv.weight.detach())
pruned_corner = torch.where(pidx.bool(), g[:, :, 0, 0], g[:, :, 0, 2])   # corner NOT in the chosen pattern
check(bool((pruned_corner != 0).any()), "pruned corners still receive gradient (STE -> pattern can flip)")

print("4b. Alg. 1 line 11: previous-layer gradient uses Mb.W (3x3) / W (1x1), not Mf.W")
import torch.nn.functional as F
for label, mod, stride, pad in [("3x3", model.layer1[0].conv1, 1, 1),
                                ("1x1", model.layer2[0].downsample[0], 2, 0)]:
    cin = mod.weight.shape[1]
    xin = torch.randn(2, cin, 8, 8, requires_grad=True)
    mod.weight.grad = None
    y = mod(xin)
    g = torch.randn_like(y)
    y.backward(g)
    with torch.no_grad():
        wbp = mod.weight * mod.kahp_bmask if label == "3x3" else mod.weight.clone()
        mf = diagonal_mask(wbp)[0] if label == "3x3" else nm_mask(wbp)
    x2 = xin.detach().requires_grad_()
    ref_x = torch.autograd.grad(F.conv2d(x2, wbp, None, stride, pad), x2, g)[0]
    fwd_x = torch.autograd.grad(F.conv2d(x2, wbp * mf, None, stride, pad), x2, g)[0]
    check(torch.allclose(xin.grad, ref_x, atol=1e-5), f"{label}: grad_x == BP with {'Mb.W' if label == '3x3' else 'dense W'}")
    check(not torch.allclose(xin.grad, fwd_x, atol=1e-5), f"{label}: grad_x differs from BP with forward weights Mf.W")
    weff = (wbp * mf).requires_grad_()
    ref_w = torch.autograd.grad(F.conv2d(xin.detach(), weff, None, stride, pad), weff, g)[0]
    if label == "3x3":
        ref_w = ref_w * mod.kahp_bmask
    check(torch.allclose(mod.weight.grad, ref_w, atol=1e-4), f"{label}: weight grad == STE grad" + (" masked by Mb" if label == "3x3" else ""))
    with torch.no_grad():
        check(torch.allclose(y, F.conv2d(xin, wbp * mf, None, stride, pad), atol=1e-5), f"{label}: forward == conv(x, Mf.W)")
model.zero_grad()

print("5. Masks are recomputed every step: patterns can flip")
p1_before, _ = kahp.pattern_stats()
opt = torch.optim.Adam(model.parameters(), lr=0.05, weight_decay=1e-4)
for _ in range(5):
    opt.zero_grad()
    model(x).logsumexp(1).sum().backward()
    opt.step()
_, flip = kahp.pattern_stats()
check(flip > 0, f"some kernels changed pattern after 5 Adam steps (flip rate {flip:.3f})")
check(all(bool((conv.weight[:, :, r, c] == 0).all()) for r, c in edges), "edge weights still exactly 0 after Adam + weight decay")

print("6. Finalize -> hard sparse model in export format")
model.eval()
with torch.no_grad():
    y_masked = model(x)
col, nm, pidx = kahp.finalize()
with torch.no_grad():
    y_sparse = model(x)
check(torch.allclose(y_masked, y_sparse, atol=1e-5), "masked forward == finalized sparse model (same outputs)")
check(type(conv) is nn.Conv2d, "layers restored to plain nn.Conv2d")
check(check_kahp_structure(model) == [], "every 3x3 kernel on P0/P1, every 1x1 group has <=2 nonzeros")
tot3 = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3))
nz3 = sum(int((m.weight != 0).sum()) for m in model.modules() if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3))
check(abs(nz3 / tot3 - 1 / 3) < 1e-3, f"3x3 density = {nz3 / tot3:.4f} (expected 0.3333)")
check(len(col) == 19 and len(nm) == 2 and col['conv1'].shape == (16, 3, 3, 3)
      and nm['layer2.0.downsample.0'].shape == (32, 16), "export mask shapes")
with torch.no_grad():
    col2, nm2, _ = KAHP(model).finalize()
check(all(torch.equal(col[k], col2[k]) for k in col), "finalize is idempotent (masks stable on a sparse model)")

print()
print("ALL TESTS PASSED" if not failures else f"{len(failures)} FAILURE(S)")
sys.exit(1 if failures else 0)
