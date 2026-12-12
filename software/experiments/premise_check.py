"""
Step 1.3: check N1's premise on real dense weights.

For every 3×3 kernel, each pattern set keeps the pattern with the largest ℓ1. Reports:
  - share of total ℓ1 kept by each set: 2 patterns, best 4 of the six, 6, 27, and all 84
    (84 = the kernel's top 3 weights, an upper bound)
  - how often each of the six wins, overall and per layer
  - how often each of the 84 wins, and in which class of pattern
  - mean |w| per kernel position, to see how special the centre weight is
Needs no GPU and no data.
"""

import json
import os
from itertools import combinations

import torch
import torch.nn as nn

from models.resnet20 import resnet20
from pruning.patterns import PATTERNS, all_3_weight_patterns, one_per_column_patterns


def _best_score(a, patterns):
    """a [N,9] |w|, patterns [K,3,3] -> best ℓ1 per kernel [N], winning index [N]."""
    return (a @ patterns.flatten(1).to(a.dtype).T).max(dim=1)


def premise_check(dense_checkpoint, out_dir):
    ckpt = torch.load(dense_checkpoint, map_location='cpu', weights_only=False)
    model = resnet20(num_classes=10)
    model.load_state_dict(ckpt['model_state_dict'])

    layers = {name: m.weight.detach().abs().view(-1, 9) for name, m in model.named_modules()
              if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3)}
    a = torch.cat(list(layers.values()))
    total = a.sum().item()
    share = lambda patterns: _best_score(a, patterns)[0].sum().item() / total

    six = PATTERNS
    all84 = all_3_weight_patterns()
    subsets = {str(s): share(six[list(s)]) for s in combinations(range(6), 4)}
    best4 = max(subsets, key=subsets.get)

    win6 = torch.bincount(_best_score(a, six)[1], minlength=6)
    win84 = torch.bincount(_best_score(a, all84)[1], minlength=84)
    rows = all84.sum(dim=2).amax(dim=1) == 1
    cols = all84.sum(dim=1).amax(dim=1) == 1
    n = a.shape[0]
    res = dict(
        kernels=n,
        l1_share_kept={'2 (P0,P1)': share(six[:2]), f'best 4 {best4}': subsets[best4],
                       '6': share(six), '27': share(one_per_column_patterns()), '84': share(all84)},
        l1_share_all_4_subsets=subsets,
        wins_6=win6.tolist(),
        wins_6_new_patterns_share=win6[2:].sum().item() / n,
        wins_6_per_layer={name: torch.bincount(_best_score(w, six)[1], minlength=6).tolist()
                          for name, w in layers.items()},
        wins_84_by_class={'permutation': win84[rows & cols].sum().item() / n,
                          'one per column, not permutation': win84[cols & ~rows].sum().item() / n,
                          'other': win84[~cols].sum().item() / n},
        wins_84_top10=[dict(pattern=all84[i].int().tolist(), share=win84[i].item() / n)
                       for i in win84.argsort(descending=True)[:10].tolist()],
        mean_abs_weight_by_position=a.mean(dim=0).view(3, 3).tolist(),
    )
    with open(os.path.join(out_dir, 'premise_check.json'), 'w') as f:
        json.dump(res, f, indent=1)

    print(f"\n[Step 1.3] {n} 3x3 kernels. Share of total l1 kept:")
    for k, v in res['l1_share_kept'].items():
        print(f"  {k:32s} {v:.3f}")
    print(f"  Six patterns: P0..P5 win {win6.tolist()} (P2-P5 {res['wins_6_new_patterns_share']:.1%}; "
          f"66.7% if there were no preference)")
    print(f"  Of all 84, winners by class: {res['wins_84_by_class']}")
    return res
