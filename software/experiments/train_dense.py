"""
Step 1.2: train a dense ResNet-20 and save the checkpoint.

Same settings, seed and call order as phase A of the post_train protocol, so the
accuracy should land near R7's dense result (89.65%). Step 1.3 and the post-train
novelty runs start from this checkpoint.
"""

import json
import os

import torch
import torch.nn as nn

import kaggle_runner as kr
from models.resnet20 import build_model


def train_dense(out_dir, epochs=300):
    cfg = kr.cfg
    kr.set_seed(cfg.seed)
    trainloader, testloader = kr.get_cifar10_loaders(cfg.batch_size, cfg.num_workers, cfg.data_dir)
    model = build_model(cfg.model).to(kr.device)
    history = []
    print(f"\n[Step 1.2] Dense training: {epochs} epochs")
    final_acc, best_acc = kr._run_epochs(model, trainloader, testloader, nn.CrossEntropyLoss(),
                                         epochs, '[D]', history=history)
    path = os.path.join(out_dir, 'resnet20_dense.pth')
    torch.save({'model_state_dict': model.state_dict(), 'test_acc': final_acc, 'model': cfg.model,
                'best_epoch_acc': best_acc, 'seed': cfg.seed, 'epochs': epochs}, path)
    res = dict(seed=cfg.seed, epochs=epochs, final_acc=final_acc, best_epoch_acc=best_acc, model=cfg.model,
               optimizer=cfg.optimizer, lr=cfg.lr, weight_decay=cfg.weight_decay,
               r7_dense_final_acc=89.65, history=history)
    with open(os.path.join(out_dir, 'train_dense.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(f"[Step 1.2] Dense final {final_acc:.2f}% (R7's dense phase: 89.65%). Saved {path}")
    return path, res
