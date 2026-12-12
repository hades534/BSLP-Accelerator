"""
Step 1.4: true flip rate of the paper's rule.

The `Flip` column in the training log compares only epoch ends, so it misses kernels
that flip and flip back within an epoch. This trains from scratch with the paper's rule
and schedule (R6 settings), compares patterns after every optimizer step, and reports
per epoch:
  step_flip_mean  mean fraction of kernels changing pattern per step
  ever_flipped    fraction that changed at least once during the epoch
  epoch_flip      fraction differing between epoch start and end (the log's `Flip`)
It covers early training only. R6's `Flip` stays near 12% until about epoch 250.
"""

import json
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

import kaggle_runner as kr
from models.resnet20 import resnet20
from pruning.kahp import KAHP


def flip_rate(out_dir, epochs=10, schedule_epochs=300):
    cfg = kr.cfg
    kr.set_seed(cfg.seed)
    trainloader, testloader = kr.get_cifar10_loaders(cfg.batch_size, cfg.num_workers, cfg.data_dir)
    model = resnet20(num_classes=10).to(kr.device)
    kahp = KAHP(model, N=cfg.nm_N, M=cfg.nm_M)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=schedule_epochs)

    history = []
    print(f"\n[Step 1.4] Per-step flips of the paper's rule: {epochs} epochs")
    prev = kahp.patterns()
    for epoch in range(1, epochs + 1):
        model.train()
        start, ever = prev.clone(), torch.zeros_like(prev, dtype=torch.bool)
        flips, steps = 0.0, 0
        for x, y in trainloader:
            x, y = x.to(kr.device), y.to(kr.device)
            optimizer.zero_grad()
            criterion(model(x), y).backward()
            optimizer.step()
            cur = kahp.patterns()
            changed = cur != prev
            flips += changed.float().mean().item()
            ever |= changed
            steps += 1
            prev = cur
        test_acc = kr.evaluate(model, testloader, criterion, kr.device)[1]
        scheduler.step()
        history.append(dict(epoch=epoch, step_flip_mean=flips / steps,
                            ever_flipped=ever.float().mean().item(),
                            epoch_flip=(prev != start).float().mean().item(), test_acc=test_acc))
        h = history[-1]
        print(f"  epoch {epoch:>3d}: per step {h['step_flip_mean']:.4f} | at least once {h['ever_flipped']:.3f} | "
              f"start vs end {h['epoch_flip']:.3f} | test {test_acc:.2f}%")

    res = dict(seed=cfg.seed, epochs=epochs, schedule_epochs=schedule_epochs, history=history)
    with open(os.path.join(out_dir, 'flip_rate.json'), 'w') as f:
        json.dump(res, f, indent=1)
    return res
