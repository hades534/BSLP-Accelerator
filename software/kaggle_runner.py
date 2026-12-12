"""
HSA Project — Kaggle-Friendly Runner
=====================================
Single-file script that runs the whole KAHP pipeline (train → prune → export)
on Kaggle or locally.

Environment: Kaggle GPU T4 | Python 3.10+ | PyTorch pre-installed

Training follows paper Algorithm 1 (Sec. III-C) via pruning/kahp.py:
  * the forward mask M_f is recomputed from the current weights on EVERY step
    (P0/P1 per Eq. 4 for 3×3, 2:4 per Eq. 2 for 1×1);
  * a straight-through estimator lets pruned weights keep learning, so patterns can flip;
  * the backward mask M_b (P0 ∪ P1) zeroes the 4 never-used edge weights and their gradients.

Two protocols from paper Sec. V-A:
  'train_time' (default): from scratch, masks from epoch 1, 300 epochs.
  'post_train'          : 300 dense epochs, then masks + 200 fine-tune epochs.

Usage (Kaggle notebook cell):
    from kaggle_runner import run_all
    run_all()                         # train_time, 300 epochs
    run_all(protocol='post_train')    # optional second experiment
Local smoke test (random data, CPU, ~1 min):
    python kaggle_runner.py --smoke
"""

import os
import sys
import time
import json
import random
import shutil

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision
import torchvision.transforms as transforms
import numpy as np

# ═══════════════════════════════════════════════════════════════════════════
# PATH SETUP — Make all project modules importable on Kaggle
# ═══════════════════════════════════════════════════════════════════════════
IS_KAGGLE = os.path.exists('/kaggle')
if IS_KAGGLE:
    BASE_DIR = '/kaggle/working'
    DATASET_DIRS = ['/kaggle/input']
    for d in DATASET_DIRS:
        if os.path.exists(d):
            for sub in os.listdir(d):
                candidate = os.path.join(d, sub, 'software')
                if os.path.exists(candidate):
                    sys.path.insert(0, candidate)
                    print(f"[Setup] Added to path: {candidate}")
    if os.path.exists(os.path.join(BASE_DIR, 'software')):
        sys.path.insert(0, os.path.join(BASE_DIR, 'software'))
        print(f"[Setup] Added to path: {os.path.join(BASE_DIR, 'software')}")
else:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(BASE_DIR, 'software'))

from models.resnet20 import build_model, resnet20
from pruning.kahp import PIECE_COUNT, KAHP, check_kahp_structure, check_pieces_structure, n8_index_bits
from pruning.patterns import BLOCK_CODE_BITS, BLOCK_MASKS, ROUTES, PatternSet, block_pieces

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION (Paper Section V-A)
# ═══════════════════════════════════════════════════════════════════════════

class Config:
    """All hyperparameters in one place, matching paper Section V-A."""
    data_dir        = os.path.join(BASE_DIR, 'data')
    checkpoint_dir  = os.path.join(BASE_DIR, 'checkpoints')
    export_dir      = os.path.join(BASE_DIR, 'hardware_mem')

    # Protocol: 'train_time' (Alg. 1 from scratch) or 'post_train' (dense → prune → fine-tune)
    protocol        = 'train_time'

    # Training (Paper: ADAM, lr=0.001 cosine-annealed, bs=256, wd=1e-4, 300 epochs)
    epochs          = 300
    batch_size      = 256
    lr              = 0.001
    weight_decay    = 1e-4
    optimizer       = 'adam'    # adam (paper) | sgd (standard CIFAR recipe, plan Phase R8)
    momentum        = 0.9       # sgd only, Nesterov
    model           = 'resnet20'   # resnet20 | resnet56

    # Post-train fine-tuning (Paper: 200 epochs, same settings)
    finetune_epochs = 200

    # KAHP
    nm_N            = 2         # N:M retain count (1×1 layers)
    nm_M            = 4         # N:M group size

    # Novelty settings (the defaults are the paper's method)
    patterns        = 2         # 2, 6, 27 or a list of pattern codes
    selector        = 'l1'      # l1, frozen, margin, srste, random, learned, pieces (N7), nested (N8)
    bp              = 'mb'      # mb (paper), mf (forward weights, as in R5)
    freeze_at       = None      # fraction of training after which masks are fixed
    val_split       = 0         # images held out of the training set for tuning
    logit_lr        = 0.1
    tau_start       = 5.0
    tau_end         = 0.1
    noise_schedule  = True
    logit_beta      = 5.0       # post-train logit start
    margin_delta    = 0.05
    srste_lambda    = 2e-4
    block_size      = 4         # N7: output channels per block (= NL, PE lines)
    lanes           = 4         # N7: input lanes (= NG, PE groups per line); lane = channel % lanes
    piece_budget    = 1.0       # N7: average pieces per block (1 = HSA's density and speed)
    max_pieces      = 3         # N7: at most this many pieces per block (1 = six shared patterns)
    piece_budgets   = (2 / 3, 1.0, 4 / 3)   # N8: the nested budgets one model is trained for

    # Reproducibility (Paper: "random seed control is applied")
    seed            = 42

    # Kaggle
    num_workers     = 2
    pin_memory      = torch.cuda.is_available()
    fake_data       = False     # True → random tensors, for local smoke tests only


cfg = Config()
cfg.val_loader = None

NOVELTY_DEFAULTS = {k: getattr(Config, k) for k in (
    'patterns', 'selector', 'bp', 'freeze_at', 'val_split', 'logit_lr', 'tau_start', 'tau_end',
    'noise_schedule', 'logit_beta', 'margin_delta', 'srste_lambda', 'seed',
    'block_size', 'lanes', 'piece_budget', 'max_pieces', 'piece_budgets',
    'model', 'optimizer', 'lr', 'weight_decay', 'momentum')}


def configure(**settings):
    """Reset the novelty settings to their defaults, then apply `settings`."""
    unknown = set(settings) - set(NOVELTY_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    for k, v in {**NOVELTY_DEFAULTS, **settings}.items():
        setattr(cfg, k, v)


def make_kahp(model, protocol):
    """KAHP with the current settings. Post-train logits start from the dense weights."""
    return KAHP(model, N=cfg.nm_N, M=cfg.nm_M, patterns=cfg.patterns, selector=cfg.selector, bp=cfg.bp,
                freeze_at=cfg.freeze_at, seed=cfg.seed, margin_delta=cfg.margin_delta,
                srste_lambda=cfg.srste_lambda, tau_start=cfg.tau_start, tau_end=cfg.tau_end,
                noise_schedule=cfg.noise_schedule, logit_beta=cfg.logit_beta,
                logit_init='l1' if protocol == 'post_train' else 'zeros', block_size=cfg.block_size,
                lanes=cfg.lanes, piece_budget=cfg.piece_budget, max_pieces=cfg.max_pieces,
                piece_budgets=cfg.piece_budgets)


def piece_format():
    """The N7 settings that define the exported format, or None when pieces are off. For N8 the
    export is the largest budget, and `budgets` lists all of them."""
    if cfg.selector == 'pieces':
        return dict(block_size=cfg.block_size, lanes=cfg.lanes, budget=cfg.piece_budget, max_pieces=cfg.max_pieces)
    if cfg.selector == 'nested':
        return dict(block_size=cfg.block_size, lanes=cfg.lanes, budget=max(cfg.piece_budgets),
                    max_pieces=cfg.max_pieces, budgets=sorted(cfg.piece_budgets))
    return None

# ═══════════════════════════════════════════════════════════════════════════
# DEVICE SETUP
# ═══════════════════════════════════════════════════════════════════════════

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n[Device] Using: {device}")
if torch.cuda.is_available():
    print(f"[Device] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[Device] GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


def set_seed(seed):
    """Seed Python, NumPy and PyTorch; make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


# ═══════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════

def find_local_cifar():
    """
    Look for an attached/cached CIFAR-10 python copy (Kaggle input or data_dir).
    Returns ('dir', root) if a 'cifar-10-batches-py' folder exists under root,
            ('tar', path) if only 'cifar-10-python.tar.gz' exists, else None.
    """
    tar = None
    for root in ('/kaggle/input', cfg.data_dir):
        if not os.path.isdir(root):
            continue
        base_depth = root.rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, filenames in os.walk(root):
            if 'cifar-10-batches-py' in dirnames:
                return ('dir', dirpath)
            if tar is None and 'cifar-10-python.tar.gz' in filenames:
                tar = os.path.join(dirpath, 'cifar-10-python.tar.gz')
            if dirpath.count(os.sep) - base_depth >= 6:   # Kaggle: input/datasets/<user>/<name>/...
                dirnames[:] = []
    return ('tar', tar) if tar else None


def load_cifar10(data_dir, transform_train, transform_test):
    """
    Use a local copy when one is attached; otherwise download. torchvision checks
    the MD5 of every file, so a corrupted or modified copy is rejected and we fall
    back to downloading instead of training on bad data.
    """
    C = torchvision.datasets.CIFAR10
    found = find_local_cifar()
    if found and found[0] == 'tar':
        # Put the archive where torchvision expects it: it verifies the MD5 and extracts without downloading
        os.makedirs(data_dir, exist_ok=True)
        dst = os.path.join(data_dir, 'cifar-10-python.tar.gz')
        if os.path.abspath(found[1]) != os.path.abspath(dst) and not os.path.exists(dst):
            print(f"[Data] Copying attached archive {found[1]}")
            shutil.copy(found[1], dst)
    elif found and found[0] == 'dir':
        try:
            sets = (C(found[1], train=True, download=False, transform=transform_train),
                    C(found[1], train=False, download=False, transform=transform_test))
            print(f"[Data] CIFAR-10: using local copy at {found[1]} (MD5 verified)")
            return sets
        except RuntimeError as e:
            print(f"[Data] Local copy at {found[1]} failed the integrity check ({e}); downloading instead")
    print(f"[Data] CIFAR-10: preparing in {data_dir} (downloads only if no verified archive is present)")
    return (C(data_dir, train=True, download=True, transform=transform_train),
            C(data_dir, train=False, download=True, transform=transform_test))


def val_split_indices(n, k):
    """Fixed train / validation split of n images, the same for every run seed."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(2026)).tolist()
    return perm[k:], perm[:k]


def get_cifar10_loaders(batch_size=128, num_workers=2, data_dir='./data'):
    """Prepare CIFAR-10 train and test dataloaders with standard augmentation."""
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    if cfg.fake_data:
        trainset = torchvision.datasets.FakeData(512, (3, 32, 32), 10, transform_test, random_offset=0)
        testset = torchvision.datasets.FakeData(256, (3, 32, 32), 10, transform_test, random_offset=1)
    else:
        trainset, testset = load_cifar10(data_dir, transform_train, transform_test)

    cfg.val_loader = None
    if cfg.val_split:
        val_source = trainset if cfg.fake_data else load_cifar10(data_dir, transform_test, transform_test)[0]
        train_idx, val_idx = val_split_indices(len(trainset), cfg.val_split)
        cfg.val_loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(val_source, val_idx), batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=cfg.pin_memory)
        trainset = torch.utils.data.Subset(trainset, train_idx)

    g = torch.Generator()
    g.manual_seed(cfg.seed)
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=cfg.pin_memory,
        worker_init_fn=_seed_worker, generator=g)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=cfg.pin_memory)

    return trainloader, testloader


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING / EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def _ref_level(kahp):
    """N8: the budget reported during training (1.0, HSA's density, when it is one of them)."""
    return kahp.levels.index(1.0) if 1.0 in kahp.levels else len(kahp.levels) // 2


def train_one_epoch(model, trainloader, criterion, optimizer, device, kahp=None):
    """Train for one epoch. Returns average loss and accuracy.
    N8 (nested budgets): every step runs every budget on the same batch and averages the losses, the
    slimmable-network rule with all widths; loss and accuracy are reported at the reference budget."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    nested = kahp is not None and len(kahp.levels) > 1
    for step, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        if nested:
            kahp.new_step(step)
            for i in range(len(kahp.levels)):
                kahp.set_level(i)
                out = model(inputs)
                l_i = criterion(out, targets)
                (l_i / len(kahp.levels)).backward()
                if i == _ref_level(kahp):
                    outputs, loss = out, l_i
            kahp.set_level(_ref_level(kahp))
        else:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    if nested:
        kahp.new_step(None)                       # the weights moved again: no cached selection
    return running_loss / total, 100. * correct / total


def evaluate(model, testloader, criterion, device):
    """Evaluate model on test set. Returns average loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return running_loss / total, 100. * correct / total


# ═══════════════════════════════════════════════════════════════════════════
# QUANTIZATION & EXPORT
# ═══════════════════════════════════════════════════════════════════════════

def quantize_to_int8(tensor, scale=None):
    """Symmetric INT8 quantization: scale = max(|tensor|) / 127"""
    if scale is None:
        abs_max = tensor.abs().max().item()
        scale = abs_max / 127.0 if abs_max > 0 else 1.0
    quantized = torch.clamp(torch.round(tensor / scale), -128, 127).to(torch.int8)
    return quantized, scale


def export_layer_3x3(weight, pattern_idx, layer_name, output_dir, n_patterns=2, bits_per_kernel=1):
    """Export 3x3 layer: 3 retained weights per kernel + pattern code. pattern_idx: [Cout,Cin] codes 0-5."""
    C_out, C_in, K_h, K_w = weight.shape
    safe_name = layer_name.replace('.', '_')
    weight_q, scale = quantize_to_int8(weight)
    weight_count = 0
    # Paper Sec. III-D / Fig. 4: w1, w2, w3 are the weights in kernel COLUMNS 1, 2, 3.
    # PE_k holds w_k. The line switch routes the kernel row: for P1, PE1 gets row 3 (aline3).

    with open(os.path.join(output_dir, f'{safe_name}_weights.mem'), 'w') as fw, \
         open(os.path.join(output_dir, f'{safe_name}_pattern_idx.mem'), 'w') as fi:
        fw.write(f"// {layer_name} [{C_out},{C_in},{K_h},{K_w}] scale={scale}\n")
        fi.write(f"// Pattern code per kernel, 0-5 = P0-P5 [{C_out},{C_in}]\n")
        for co in range(C_out):
            for ci in range(C_in):
                code = int(pattern_idx[co, ci])
                fi.write(str(code))
                for kw, kh in enumerate(ROUTES[code]):
                    val = weight_q[co, ci, kh, kw].item()
                    if val < 0:
                        val += 256
                    fw.write(f"{val:02X}\n")
                    weight_count += 1
            fi.write('\n')

    total = C_out * C_in * K_h * K_w
    idx_bits = C_out * C_in * bits_per_kernel
    with open(os.path.join(output_dir, f'{safe_name}_meta.txt'), 'w') as f:
        f.write(f"layer: {layer_name}\nshape: [{C_out},{C_in},{K_h},{K_w}]\n")
        f.write(f"scale: {scale}\ntotal: {total}\nretained: {weight_count}\n")
        f.write(f"sparsity: {1.0 - weight_count/total:.4f}\nidx_bits: {idx_bits}\n")
        f.write(f"pattern_set: {n_patterns}\n")
        f.write("weight_order: column\n")   # w1,w2,w3 = kernel columns 0,1,2 (paper Fig. 4)

    print(f"  {layer_name} (3x3): {weight_count}/{total} "
          f"({weight_count/total:.1%}), {idx_bits} idx bits")
    return weight_count, idx_bits


def export_layer_pieces(weight, kernel_codes, layer_name, output_dir, block_size):
    """
    Export an N7 3x3 layer. Index: one 4-bit block code per (block of `block_size` output channels,
    input channel), written as one hex digit per channel and one line per block. Weights: for every
    kernel (co, ci) and every piece of its block in bit order (the order the passes run in), the
    3 weights of that piece in column order, as for a single pattern.
    """
    C_out, C_in, K_h, K_w = weight.shape
    safe_name = layer_name.replace('.', '_')
    weight_q, scale = quantize_to_int8(weight)
    codes = kernel_codes[::block_size]
    assert torch.equal(kernel_codes, codes.repeat_interleave(block_size, dim=0)), "block codes differ in a block"
    weight_count = 0
    with open(os.path.join(output_dir, f'{safe_name}_weights.mem'), 'w') as fw, \
         open(os.path.join(output_dir, f'{safe_name}_block_code.mem'), 'w') as fi:
        fw.write(f"// {layer_name} [{C_out},{C_in},{K_h},{K_w}] scale={scale} pieces\n")
        fi.write(f"// Block code per (block of {block_size} output channels, input channel) [{C_out // block_size},{C_in}]\n")
        for b in range(C_out // block_size):
            fi.write(''.join(f"{int(c):X}" for c in codes[b]) + '\n')
        for co in range(C_out):
            for ci in range(C_in):
                for p in block_pieces(int(codes[co // block_size, ci])):
                    for kw, kh in enumerate(ROUTES[p]):
                        val = weight_q[co, ci, kh, kw].item()
                        fw.write(f"{val + 256 if val < 0 else val:02X}\n")
                        weight_count += 1

    total = C_out * C_in * K_h * K_w
    idx_bits = (C_out // block_size) * C_in * BLOCK_CODE_BITS
    pieces = int(PIECE_COUNT[codes].sum())
    with open(os.path.join(output_dir, f'{safe_name}_meta.txt'), 'w') as f:
        f.write(f"layer: {layer_name}\nshape: [{C_out},{C_in},{K_h},{K_w}]\n")
        f.write(f"scale: {scale}\ntotal: {total}\nretained: {weight_count}\n")
        f.write(f"sparsity: {1.0 - weight_count/total:.4f}\nidx_bits: {idx_bits}\n")
        f.write(f"format: pieces\nblock_size: {block_size}\npieces: {pieces}\n")
        f.write("weight_order: column\n")

    print(f"  {layer_name} (3x3 pieces): {weight_count}/{total} "
          f"({weight_count/total:.1%}), {pieces / codes.numel():.2f} pieces/block, {idx_bits} idx bits")
    return weight_count, idx_bits


def export_layer_1x1(weight, nm_mask, layer_name, output_dir):
    """Export 1x1 layer: retained weights + N:M bitmask."""
    C_out, C_in = weight.shape[0], weight.shape[1]
    safe_name = layer_name.replace('.', '_')
    weight_q, scale = quantize_to_int8(weight)
    weight_count = 0
    M = 4

    with open(os.path.join(output_dir, f'{safe_name}_weights.mem'), 'w') as fw, \
         open(os.path.join(output_dir, f'{safe_name}_nm_idx.mem'), 'w') as fi:
        fw.write(f"// {layer_name} [{C_out},{C_in},1,1] scale={scale} 2:4\n")
        fi.write(f"// N:M bitmask per group of {M} [{C_out},{C_in}]\n")
        for co in range(C_out):
            for g in range((C_in + M - 1) // M):
                start = g * M
                end = min(start + M, C_in)
                for ci in range(start, end):
                    kept = nm_mask[co, ci] > 0 if nm_mask is not None else True
                    fi.write('1' if kept else '0')
                    if kept:
                        val = weight_q[co, ci, 0, 0].item()
                        if val < 0:
                            val += 256
                        fw.write(f"{val:02X}\n")
                        weight_count += 1
            fi.write('\n')

    total = C_out * C_in
    num_groups = C_out * ((C_in + M - 1) // M)
    with open(os.path.join(output_dir, f'{safe_name}_meta.txt'), 'w') as f:
        f.write(f"layer: {layer_name}\nshape: [{C_out},{C_in},1,1]\n")
        f.write(f"scale: {scale}\ntotal: {total}\nretained: {weight_count}\n")
        f.write(f"sparsity: {1.0 - weight_count/total:.4f}\n")
        f.write(f"nm_groups: {num_groups}\nidx_bits: {num_groups * M}\n")

    print(f"  {layer_name} (1x1): {weight_count}/{total} "
          f"({weight_count/total:.1%}), {num_groups*M} idx bits")
    return weight_count, num_groups * M


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: TRAIN WITH KAHP (Paper Algorithm 1)
# ═══════════════════════════════════════════════════════════════════════════

def _header():
    print(f"\n{'Epoch':>9} | {'Train Loss':>10} | {'Train Acc':>9} | "
          f"{'Test Loss':>9} | {'Test Acc':>9} | {'LR':>8} | {'P1':>5} | {'Flip':>6}")
    print("-" * 90)


def _run_epochs(model, trainloader, testloader, criterion, epochs, tag,
                kahp=None, history=None):
    """Train `epochs` epochs with a fresh ADAM + cosine schedule (paper settings).
    Returns (final_test_acc, best_test_acc)."""
    params = [dict(params=list(model.parameters()))]
    logits = kahp.logit_parameters() if kahp is not None else []
    if logits:                                    # own group: no weight decay, own learning rate
        params.append(dict(params=logits, lr=cfg.logit_lr, weight_decay=0.0))
    if cfg.optimizer == 'sgd':
        optimizer = optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, nesterov=True,
                              weight_decay=cfg.weight_decay)
    else:
        optimizer = optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    best_acc, test_acc = 0.0, 0.0
    if kahp is not None:
        kahp.pattern_stats()                      # reference point for the flip rate
    _header()
    for epoch in range(1, epochs + 1):
        if kahp is not None:
            kahp.set_progress((epoch - 1) / epochs)
        train_loss, train_acc = train_one_epoch(model, trainloader, criterion, optimizer, device, kahp)
        test_loss, test_acc = evaluate(model, testloader, criterion, device)
        lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        best_acc = max(best_acc, test_acc)
        p1, flip = kahp.pattern_stats() if kahp is not None else (float('nan'), float('nan'))
        if history is not None:
            h = dict(phase=tag, epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                     test_loss=test_loss, test_acc=test_acc, lr=lr, p1=p1, flip=flip)
            if cfg.val_loader is not None:
                h['val_acc'] = evaluate(model, cfg.val_loader, criterion, device)[1]
            if kahp is not None:
                h.update(usage=kahp.pattern_usage(), logit_confidence=kahp.logit_confidence())
            history.append(h)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"{epoch:>5d} {tag} | {train_loss:>10.4f} | {train_acc:>8.2f}% | "
                  f"{test_loss:>9.4f} | {test_acc:>8.2f}% | {lr:>8.6f} | "
                  f"{p1:>5.3f} | {flip:>6.4f}")
    return test_acc, best_acc


def _n8_levels(model, level_codes, nm_masks, pf, trainloader, testloader, criterion):
    """
    N8: accuracy at every budget of one trained model. Each budget keeps its prefix of the pieces;
    BN statistics are recomputed per budget (they fold into that budget's requantisation in hardware).
    Also the index bits of the two candidate formats (plan Phase R3). Returns (levels, index).
    """
    import copy
    levels = []
    for i, budget in enumerate(pf['budgets']):
        m = copy.deepcopy(model)
        codes = {}
        with torch.no_grad():
            for name, mod in m.named_modules():
                if name in level_codes:
                    codes[name] = level_codes[name][i]
                    mod.weight.mul_(BLOCK_MASKS[codes[name]].to(mod.weight.device, mod.weight.dtype))
        bad = check_pieces_structure(m, codes, pf['block_size'], pf['lanes'], budget, pf['max_pieces'])
        if bad:
            raise RuntimeError(f"N8 budget {budget}: structure check failed:\n  " + "\n  ".join(bad))
        if i > 0:
            prev = torch.cat([level_codes[n][i - 1].flatten() for n in level_codes])
            cur = torch.cat([level_codes[n][i].flatten() for n in level_codes])
            if not bool(((BLOCK_MASKS[prev] * (1 - BLOCK_MASKS[cur])).sum() == 0)):
                raise RuntimeError(f"N8 budget {budget}: not nested in the previous budget")
        _bn_recalibrate(m, trainloader)
        row = dict(budget=budget, mean_pieces=PIECE_COUNT[torch.cat([c.flatten() for c in codes.values()])]
                   .float().mean().item(), test_acc=evaluate(m, testloader, criterion, device)[1])
        if cfg.val_loader is not None:
            row['val_acc'] = evaluate(m, cfg.val_loader, criterion, device)[1]
        levels.append(row)
    total = sum(mod.weight.numel() for mod in model.modules() if isinstance(mod, nn.Conv2d))
    nm_bits = sum(v.numel() for v in nm_masks.values())
    bits = n8_index_bits(level_codes, pf['block_size'], pf['lanes'], pf['budgets'])
    index = dict(a_bits=bits['a'] + nm_bits, b_bits=bits['b'] + nm_bits, a_bits_per_block=bits['a_bits_per_block'],
                 a_reduction_pct=100 * (1 - (bits['a'] + nm_bits) / total),
                 b_reduction_pct=100 * (1 - (bits['b'] + nm_bits) / total))
    print("\n  N8, one model at every budget (BN statistics recomputed per budget):")
    for r in levels:
        print(f"    budget {r['budget']:.3f}: {r['mean_pieces']:.3f} pieces/kernel, test {r['test_acc']:.2f}%"
              + (f", val {r['val_acc']:.2f}%" if 'val_acc' in r else ''))
    print(f"  N8 index: (a) block codes {index['a_bits']:,} bits ({index['a_reduction_pct']:.1f}% reduction, "
          f"{index['a_bits_per_block']} bits/block); (b) job lists {index['b_bits']:,} bits "
          f"({index['b_reduction_pct']:.1f}%)")
    return levels, index


def step1_train_and_prune(protocol=None, epochs=None, finetune_epochs=None, dense_checkpoint=None):
    """
    Train ResNet-20 on CIFAR-10 with KAHP.

    The reported accuracy is the FINAL-epoch accuracy of the pruned model (no
    test-set checkpoint picking). The best epoch is logged for reference only.
    Returns (model, summary dict).
    """
    protocol = protocol or cfg.protocol
    epochs = epochs or cfg.epochs
    finetune_epochs = finetune_epochs or cfg.finetune_epochs
    assert protocol in ('train_time', 'post_train'), protocol

    print("\n" + "=" * 70)
    print(f"  STEP 1: KAHP training — protocol = {protocol}")
    print("=" * 70)
    set_seed(cfg.seed)

    trainloader, testloader = get_cifar10_loaders(cfg.batch_size, cfg.num_workers, cfg.data_dir)
    print(f"CIFAR-10: {len(trainloader.dataset)} train, {len(testloader.dataset)} test")

    model = build_model(cfg.model).to(device)
    criterion = nn.CrossEntropyLoss()
    print(f"{cfg.model}: {sum(p.numel() for p in model.parameters()):,} parameters | seed {cfg.seed} | "
          f"{cfg.optimizer} lr {cfg.lr} wd {cfg.weight_decay}")
    print("Columns: P1 = fraction of 3x3 kernels on P1, "
          "Flip = fraction that changed pattern this epoch")

    history = []
    pset = PatternSet(cfg.patterns)
    summary = dict(protocol=protocol, seed=cfg.seed, lr=cfg.lr, model=cfg.model, optimizer=cfg.optimizer,
                   batch_size=cfg.batch_size, weight_decay=cfg.weight_decay,
                   patterns=pset.codes, selector=cfg.selector, bp=cfg.bp, freeze_at=cfg.freeze_at,
                   val_split=cfg.val_split, logit_lr=cfg.logit_lr, tau_start=cfg.tau_start,
                   tau_end=cfg.tau_end, noise_schedule=cfg.noise_schedule, logit_beta=cfg.logit_beta,
                   margin_delta=cfg.margin_delta, srste_lambda=cfg.srste_lambda, pieces=piece_format())
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

    if protocol == 'post_train':
        if dense_checkpoint:
            print(f"\n[Phase A] Dense model from {dense_checkpoint}")
            dense = torch.load(dense_checkpoint, map_location=device, weights_only=False)
            model.load_state_dict(dense['model_state_dict'])
            dense_acc = dense_best = evaluate(model, testloader, criterion, device)[1]
        else:
            print(f"\n[Phase A] Dense training: {epochs} epochs")
            dense_acc, dense_best = _run_epochs(model, trainloader, testloader, criterion,
                                                epochs, '[D]', history=history)
            torch.save({'model_state_dict': model.state_dict(), 'test_acc': dense_acc, 'seed': cfg.seed},
                       os.path.join(cfg.checkpoint_dir, 'resnet20_dense.pth'))
        summary.update(dense_final_acc=dense_acc, dense_best_acc=dense_best)
        kahp = make_kahp(model, protocol)
        _, pruned_acc = evaluate(model, testloader, criterion, device)
        summary['acc_right_after_pruning'] = pruned_acc
        print(f"\n  Dense final acc: {dense_acc:.2f}% | right after KAHP masks: {pruned_acc:.2f}%")
        print(f"\n[Phase B] Fine-tuning with KAHP: {finetune_epochs} epochs")
        final_acc, best_acc = _run_epochs(model, trainloader, testloader, criterion,
                                          finetune_epochs, '[F]', kahp=kahp, history=history)
    else:
        kahp = make_kahp(model, protocol)
        print(f"\nTrain-time KAHP from scratch: {epochs} epochs, selector {cfg.selector}, "
              f"{len(pset)} patterns, bp {cfg.bp}, freeze_at {cfg.freeze_at}")
        if piece_format():
            print(f"  Pieces: {piece_format()}  (P1 column = mean pieces per kernel)")
        final_acc, best_acc = _run_epochs(model, trainloader, testloader, criterion,
                                          epochs, '[K]', kahp=kahp, history=history)

    # Pre-finalize state: dropped weights and logits still exist here, and finalize removes them
    torch.save({'model_state_dict': model.state_dict(), 'patterns': kahp.patterns().cpu(),
                'logits': [x.detach().cpu() for x in kahp.logit_parameters()]},
               os.path.join(cfg.checkpoint_dir, 'resnet20_prefinalize.pth'))

    # Hard-apply the final masks and verify the structure
    column_masks, nm_masks, pattern_indices = kahp.finalize()
    pf = piece_format()
    if pf:
        problems = check_pieces_structure(model, pattern_indices, pf['block_size'], pf['lanes'],
                                          pf['budget'], pf['max_pieces'])
    else:
        problems = check_kahp_structure(model, cfg.nm_N, cfg.nm_M, pset.codes)
    if problems:
        raise RuntimeError("KAHP structure check failed:\n  " + "\n  ".join(problems))
    _, sparse_acc = evaluate(model, testloader, criterion, device)
    if cfg.val_loader is not None:
        summary['final_val_acc'] = evaluate(model, cfg.val_loader, criterion, device)[1]
    if pf and 'budgets' in pf:
        summary['levels'], summary['n8_index'] = _n8_levels(model, kahp.level_codes, nm_masks, pf,
                                                            trainloader, testloader, criterion)

    all_codes = torch.cat([v.flatten() for v in pattern_indices.values()])
    if pf:                                       # kernels keeping 0, 1, 2 and 3 pieces
        usage = {f'k{k}': int((PIECE_COUNT[all_codes] == k).sum()) for k in range(4)}
    else:
        usage = {f'P{c}': int((all_codes == c).sum()) for c in pset.codes}
    summary.update(final_acc=sparse_acc, best_epoch_acc=best_acc, pattern_usage=usage)

    ckpt_path = os.path.join(cfg.checkpoint_dir, 'resnet20_kahp_final.pth')
    torch.save({'model_state_dict': model.state_dict(), 'test_acc': sparse_acc,
                'column_masks': column_masks, 'nm_masks': nm_masks,
                'pattern_indices': pattern_indices, 'pattern_codes': pset.codes,
                'model': cfg.model, 'piece_format': pf, 'level_codes': kahp.level_codes if pf and 'budgets' in pf else None,
                'summary': summary}, ckpt_path)
    summary['history'] = history

    print("\n" + "=" * 60)
    print("KAHP RESULTS SUMMARY")
    print("=" * 60)
    if protocol == 'post_train':
        print(f"  Dense accuracy (final epoch):   {summary['dense_final_acc']:.2f}%")
        print(f"  Right after pruning:            {summary['acc_right_after_pruning']:.2f}%")
    print(f"  KAHP accuracy (final, sparse):  {sparse_acc:.2f}%   <- reported number")
    print(f"  Best epoch (reference only):    {best_acc:.2f}%")
    print(f"  Paper (Table II, ResNet-20):    90.58%")
    print(f"  Kernels per {'piece count' if pf else 'pattern'}: {usage}  | structure check: OK")
    return model, summary


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: EXPORT FOR HARDWARE
# ═══════════════════════════════════════════════════════════════════════════

def step3_export_for_hardware(checkpoint_path=None):
    """Export pruned weights + pattern/NM indices as .mem files. Returns (dir, stats)."""
    checkpoint_path = checkpoint_path or os.path.join(
        cfg.checkpoint_dir, 'resnet20_kahp_final.pth')

    print("\n" + "=" * 70)
    print("  STEP 2: Export Sparse Weights for Hardware")
    print("=" * 70)

    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = build_model(ckpt.get('model', 'resnet20'))
    model.load_state_dict(ckpt['model_state_dict'])
    pattern_indices = ckpt.get('pattern_indices', {})
    nm_masks = ckpt.get('nm_masks', {})
    pset = PatternSet(ckpt.get('pattern_codes', 2))
    pf = ckpt.get('piece_format')
    print(f"Loaded: {checkpoint_path} (acc: {ckpt.get('test_acc', 'N/A')}%)")
    if pf:
        problems = check_pieces_structure(model, pattern_indices, pf['block_size'], pf['lanes'],
                                          pf['budget'], pf['max_pieces'])
    else:
        problems = check_kahp_structure(model, cfg.nm_N, cfg.nm_M, pset.codes)
    if problems or not pattern_indices:
        raise RuntimeError(f"Refusing to export: checkpoint is not KAHP-pruned {problems}")

    os.makedirs(cfg.export_dir, exist_ok=True)
    print(f"\nExporting to: {cfg.export_dir}")
    total_exported = 0
    total_original = 0
    total_kahp_idx = 0

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            weight = module.weight.data
            if module.kernel_size == (3, 3) and pf:
                count, idx = export_layer_pieces(weight, pattern_indices[name], name, cfg.export_dir,
                                                 pf['block_size'])
            elif module.kernel_size == (3, 3):
                count, idx = export_layer_3x3(
                    weight, pattern_indices[name], name, cfg.export_dir, len(pset), pset.bits)
            elif module.kernel_size == (1, 1):
                count, idx = export_layer_1x1(
                    weight, nm_masks.get(name), name, cfg.export_dir)
            else:
                continue
            total_exported += count
            total_original += weight.numel()
            total_kahp_idx += idx

    compression = total_original / total_exported if total_exported > 0 else 1
    nm_total = sum(m.weight.numel() for m in model.modules()
                   if isinstance(m, nn.Conv2d))
    reduction = (1.0 - total_kahp_idx / nm_total) * 100 if nm_total > 0 else 0

    print(f"\n{'='*60}")
    print(f"  Weights: {total_exported}/{total_original} ({compression:.2f}x)")
    print(f"  KAHP index bits:   {total_kahp_idx:,}")
    print(f"  Pure N:M idx bits: {nm_total:,}")
    print(f"  Index reduction:   {reduction:.1f}%")
    print(f"  Paper target:      88.7% on ResNet-20")
    print(f"{'='*60}")

    sample_input = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(cfg.seed))
    act_q, scale = quantize_to_int8(sample_input)
    act_file = os.path.join(cfg.export_dir, 'sample_activations.mem')
    with open(act_file, 'w') as f:
        f.write(f"// Sample activations [1,3,32,32] scale={scale}\n")
        for val in act_q.flatten():
            v = val.item()
            if v < 0:
                v += 256
            f.write(f"{v:02X}\n")

    stats = dict(weights_retained=total_exported, weights_total=total_original,
                 compression=compression, kahp_index_bits=total_kahp_idx,
                 nm_index_bits=nm_total, index_reduction_pct=reduction)
    return cfg.export_dir, stats


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: ACCURACY CHECKS (Phase 2)
# ═══════════════════════════════════════════════════════════════════════════

def load_model_from_mem(checkpoint_path, mem_dir):
    """Checkpoint model whose conv weights are replaced by the exported INT8 .mem values × scale."""
    from golden.hsa_golden import load_layer
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = build_model(ckpt.get('model', 'resnet20'))
    model.load_state_dict(ckpt['model_state_dict'])
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            L = load_layer(mem_dir, name)
            m.weight.data = torch.from_numpy(L['w'].astype(np.float32)) * L['scale']
    return model


def _add_act_quant(model, loader, n_batches=20):
    """Per-tensor symmetric INT8 fake-quant on every conv input, scale = max|x| over calibration batches."""
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    amax = {m: 0.0 for m in convs}
    hooks = [m.register_forward_pre_hook(
        lambda mod, inp: amax.__setitem__(mod, max(amax[mod], inp[0].abs().max().item())))
        for m in convs]
    model.eval()
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            if i >= n_batches:
                break
            model(x.to(device))
    for h in hooks:
        h.remove()

    def fq(mod, inp):
        s = amax[mod] / 127.0 if amax[mod] > 0 else 1.0
        return (torch.clamp(torch.round(inp[0] / s), -128, 127) * s,)
    for m in convs:
        m.register_forward_pre_hook(fq)
    return model


def _bn_recalibrate(model, loader):
    """Recompute BN running stats with the final (fixed) masks: cumulative average over one train pass."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    model.train()
    with torch.no_grad():
        for x, _ in loader:
            model(x.to(device))
    model.eval()
    return model


def step3_accuracy_checks(checkpoint_path=None, mem_dir=None):
    """
    Phase 2 checks on the final pruned model. The reported KAHP number stays the FP32 one;
    the BN-recalibration result is a DIAGNOSTIC (not part of paper Alg. 1).
    """
    import copy
    checkpoint_path = checkpoint_path or os.path.join(cfg.checkpoint_dir, 'resnet20_kahp_final.pth')
    mem_dir = mem_dir or cfg.export_dir
    print("\n" + "=" * 70)
    print("  STEP 3: Accuracy checks (FP32 / rebuilt from .mem / INT8 / BN diagnostic)")
    print("=" * 70)
    trainloader, testloader = get_cifar10_loaders(cfg.batch_size, cfg.num_workers, cfg.data_dir)
    criterion = nn.CrossEntropyLoss()

    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    fp32 = build_model(ckpt.get('model', 'resnet20'))
    fp32.load_state_dict(ckpt['model_state_dict'])
    fp32.to(device)
    rebuilt = load_model_from_mem(checkpoint_path, mem_dir).to(device)
    w8a8 = _add_act_quant(copy.deepcopy(rebuilt), trainloader)
    bn_fp32 = _bn_recalibrate(copy.deepcopy(fp32), trainloader)

    res = {}
    for key, m in [('acc_fp32', fp32), ('acc_rebuilt_w8', rebuilt),
                   ('acc_w8a8', w8a8), ('acc_bn_recal_fp32_diag', bn_fp32)]:
        res[key] = evaluate(m, testloader, criterion, device)[1]
    res['int8_loss_pct'] = res['acc_fp32'] - res['acc_w8a8']

    print(f"  FP32 pruned model (reported):         {res['acc_fp32']:.2f}%")
    print(f"  Rebuilt from .mem (INT8 weights):     {res['acc_rebuilt_w8']:.2f}%")
    print(f"  W8A8 (INT8 weights + activations):    {res['acc_w8a8']:.2f}%   "
          f"(loss {res['int8_loss_pct']:+.2f}, paper 0.29)")
    print(f"  Diagnostic: BN stats recalibrated:    {res['acc_bn_recal_fp32_diag']:.2f}%")
    return res


def accuracy_checks(checkpoint_path, mem_dir):
    """Run Step 3 alone on an existing checkpoint + export (e.g. uploaded as a Kaggle dataset)."""
    res = step3_accuracy_checks(checkpoint_path, mem_dir)
    print(json.dumps(res, indent=1))
    return res


# ═══════════════════════════════════════════════════════════════════════════
# RUN ALL
# ═══════════════════════════════════════════════════════════════════════════

def run_all(protocol=None, epochs=None, finetune_epochs=None, cleanup=True, dense_checkpoint=None, **settings):
    """Train with KAHP → export .mem files → write run_summary.json → zip hardware_mem.
    `settings` are the novelty settings, e.g. patterns=6, selector='learned', bp='mf', freeze_at=0.9, seed=43.
    Pattern sets beyond P0-P5 (the 27-pattern control run) have no hardware export or INT8 checks."""
    configure(**settings)
    protocol = protocol or cfg.protocol
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  HSA — Kernel-Aware Hybrid Pruning for ResNet-20           ║")
    print("║  Alg. 1: per-step P0/P1 + 2:4 masks, STE, backward mask    ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    t0 = time.time()
    model, summary = step1_train_and_prune(protocol, epochs, finetune_epochs, dense_checkpoint)
    export_dir = cfg.export_dir
    os.makedirs(export_dir, exist_ok=True)
    if max(PatternSet(cfg.patterns).codes) <= 5:
        export_dir, stats = step3_export_for_hardware()
        summary.update(stats)
        summary.update(step3_accuracy_checks())
    # Keep the checkpoints inside the zip so later checks don't need retraining
    for name in ('resnet20_kahp_final.pth', 'resnet20_prefinalize.pth', 'resnet20_dense.pth'):
        path = os.path.join(cfg.checkpoint_dir, name)
        if os.path.exists(path):
            shutil.copy(path, export_dir)
    summary['total_minutes'] = (time.time() - t0) / 60

    # Keep the numbers inside the zip so they survive the Kaggle session
    with open(os.path.join(export_dir, 'run_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Protocol:        {protocol}")
    print(f"  Total time:      {summary['total_minutes']:.1f} minutes")
    print(f"  Final KAHP acc:  {summary['final_acc']:.2f}%")
    if 'acc_w8a8' in summary:
        print(f"  Index reduction: {summary['index_reduction_pct']:.1f}%")
        print(f"  W8A8 acc:        {summary['acc_w8a8']:.2f}%  (INT8 loss {summary['int8_loss_pct']:+.2f})")
    print(f"  Hardware files:  {export_dir} (+ run_summary.json)")

    if cleanup:
        if os.path.exists(cfg.data_dir):
            shutil.rmtree(cfg.data_dir, ignore_errors=True)
        if os.path.exists(cfg.checkpoint_dir):
            shutil.rmtree(cfg.checkpoint_dir, ignore_errors=True)
        zip_path = os.path.join(BASE_DIR, 'hardware_mem')
        shutil.make_archive(zip_path, 'zip', BASE_DIR, 'hardware_mem')
        print(f"  [Output] Created {zip_path}.zip")
        print(f"  [Cleanup] Removed data/ and checkpoints/. Only hardware_mem/ (with the .pth) remains.")
    return summary


# ═══════════════════════════════════════════════════════════════════════════
# QUICK TESTS
# ═══════════════════════════════════════════════════════════════════════════

def quick_test():
    """Real CIFAR-10, 3 epochs per phase: checks the whole pipeline end-to-end on Kaggle (~3 min)."""
    print("Running QUICK TEST (3 epochs)...\n")
    run_all(epochs=3, finetune_epochs=3)


def smoke_test(tmp_dir=None):
    """Random data on CPU, both protocols and every novelty mode. No download. For local checks."""
    import tempfile
    tmp_dir = tmp_dir or tempfile.mkdtemp(prefix='kahp_smoke_')
    cfg.fake_data, cfg.num_workers = True, 0
    cfg.checkpoint_dir = os.path.join(tmp_dir, 'checkpoints')
    cfg.export_dir = os.path.join(tmp_dir, 'hardware_mem')
    cfg.data_dir = os.path.join(tmp_dir, 'data')
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    for protocol in ('train_time', 'post_train'):
        s = run_all(protocol=protocol, epochs=1, finetune_epochs=1, cleanup=False)
        assert abs(s['index_reduction_pct'] - 88.0) < 0.1, s['index_reduction_pct']
    # 2 epochs, so that freeze_at=0.5 reaches the frozen tail. Index reduction by pattern set:
    modes = [(dict(patterns=6, bp='mb'), 66.0), (dict(patterns=6, bp='mf'), 66.0),
             (dict(patterns=2, bp='mf'), 88.0),
             (dict(patterns=[0, 1, 2, 3]), 77.0),
             (dict(patterns=2, selector='learned', freeze_at=0.5), 88.0),
             (dict(patterns=6, selector='learned', freeze_at=0.5), 66.0),
             (dict(patterns=6, selector='frozen', freeze_at=0.5), 66.0),
             (dict(patterns=6, selector='margin'), 66.0), (dict(patterns=6, selector='srste'), 66.0),
             (dict(patterns=6, selector='random', val_split=128), 66.0),
             (dict(patterns=6, selector='pieces', freeze_at=0.5), 88.0),
             (dict(patterns=6, selector='pieces', freeze_at=0.5, piece_budget=4 / 3), 88.0),
             (dict(patterns=6, selector='pieces', freeze_at=0.5, max_pieces=1), 88.0),
             (dict(patterns=6, selector='pieces', block_size=1), 55.0),
             (dict(patterns=6, selector='nested', freeze_at=0.5), 88.0)]
    for settings, reduction in modes:
        print(f"\n--- Smoke mode: {settings}")
        s = run_all(protocol='train_time', epochs=2, cleanup=False, **settings)
        assert abs(s['index_reduction_pct'] - reduction) < 0.1, (settings, s['index_reduction_pct'])
    s = run_all(protocol='post_train', epochs=1, finetune_epochs=2, cleanup=False,
                patterns=6, selector='learned', freeze_at=0.5)
    assert abs(s['index_reduction_pct'] - 66.0) < 0.1, s['index_reduction_pct']
    s = run_all(protocol='train_time', epochs=1, cleanup=False, patterns=27, selector='learned')
    assert 'acc_w8a8' not in s
    configure()
    print(f"\nSMOKE TEST OK — outputs in {tmp_dir}")
    return tmp_dir


# ═══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    if '--smoke' in sys.argv:
        smoke_test()
    else:
        # quick_test()                  # ~3 min: verify the pipeline on Kaggle first
        run_all()                       # train_time, 300 epochs (~1.5–2 h on T4)
