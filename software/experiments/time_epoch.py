"""
Step 1.5: time one training epoch of the paper's rule on this machine.

    cd software
    python experiments/time_epoch.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch.nn as nn
import torch.optim as optim

import kaggle_runner as kr
from models.resnet20 import resnet20
from pruning.kahp import KAHP


def time_epoch():
    cfg = kr.cfg
    kr.set_seed(cfg.seed)
    trainloader, _ = kr.get_cifar10_loaders(cfg.batch_size, cfg.num_workers, cfg.data_dir)
    model = resnet20(num_classes=10).to(kr.device)
    KAHP(model, N=cfg.nm_N, M=cfg.nm_M)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    t0 = time.time()
    kr.train_one_epoch(model, trainloader, nn.CrossEntropyLoss(), optimizer, kr.device)
    dt = time.time() - t0
    print(f"[Step 1.5] {kr.device}: {dt:.1f} s per epoch, about {dt * 300 / 3600:.1f} h for 300 epochs "
          f"(no test passes; first epoch includes start-up)")
    return dt


if __name__ == '__main__':
    time_epoch()
