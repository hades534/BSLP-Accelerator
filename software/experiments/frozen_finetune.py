"""
Step 1.1: frozen-mask test on R7.

Fine-tunes the finalized R7 model with its masks fixed. Pruned weights stay exactly
zero: their gradients are masked, and Adam's weight decay adds nothing on a zero weight.
Dropped weights are already gone in R7, so the gain is only a lower bound on what
freezing the masks during training could give.

R7's BN recalibration alone gained 0.93 points, so the result reports the BN-only
accuracy next to the fine-tuned one.
"""

import copy
import json
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

import kaggle_runner as kr
from models.resnet20 import resnet20


def _install_mask_hooks(model, ckpt):
    """Mask the gradient of every pruned weight. Returns the masks by layer name."""
    masks = {}
    for name, m in model.named_modules():
        if not isinstance(m, nn.Conv2d):
            continue
        if m.kernel_size == (3, 3):
            mask = ckpt['column_masks'][name]
        else:
            mask = ckpt['nm_masks'][name].view_as(m.weight)
        mask = mask.to(m.weight.device, m.weight.dtype)
        if bool(((m.weight != 0) & (mask == 0)).any()):
            raise RuntimeError(f"{name}: nonzero weight outside its mask; not a finalized checkpoint")
        m.weight.register_hook(lambda g, mk=mask: g * mk)
        masks[name] = mask
    return masks


def frozen_finetune(checkpoint_path, out_dir, epochs=30, lr=1e-4):
    cfg = kr.cfg
    kr.set_seed(cfg.seed)
    trainloader, testloader = kr.get_cifar10_loaders(cfg.batch_size, cfg.num_workers, cfg.data_dir)
    criterion = nn.CrossEntropyLoss()

    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = resnet20(num_classes=10)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(kr.device)

    start_acc = kr.evaluate(model, testloader, criterion, kr.device)[1]
    bn_acc = kr.evaluate(kr._bn_recalibrate(copy.deepcopy(model), trainloader),
                         testloader, criterion, kr.device)[1]
    print(f"\n[Step 1.1] R7 as saved: {start_acc:.2f}% | BN recalibrated only: {bn_acc:.2f}%")

    masks = _install_mask_hooks(model, ckpt)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    history = []
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = kr.train_one_epoch(model, trainloader, criterion, optimizer, kr.device)
        te_loss, te_acc = kr.evaluate(model, testloader, criterion, kr.device)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            test_loss=te_loss, test_acc=te_acc, lr=optimizer.param_groups[0]['lr']))
        scheduler.step()
        print(f"  epoch {epoch:>3d}/{epochs}: train {tr_acc:.2f}%  test {te_acc:.2f}%")

    for name, m in model.named_modules():
        if name in masks and bool(((m.weight != 0) & (masks[name] == 0)).any()):
            raise RuntimeError(f"{name}: a pruned weight became nonzero")

    last = [h['test_acc'] for h in history[-10:]]
    res = dict(lr=lr, epochs=epochs, seed=cfg.seed, start_acc=start_acc, bn_only_acc=bn_acc,
               final_acc=history[-1]['test_acc'], last10_mean=sum(last) / len(last),
               last10_min=min(last), last10_max=max(last),
               gain_vs_start=history[-1]['test_acc'] - start_acc,
               gain_vs_bn_only=history[-1]['test_acc'] - bn_acc, history=history)
    with open(os.path.join(out_dir, 'frozen_finetune.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(f"[Step 1.1] Final {res['final_acc']:.2f}%: {res['gain_vs_start']:+.2f} vs R7, "
          f"{res['gain_vs_bn_only']:+.2f} vs BN only")
    return res
