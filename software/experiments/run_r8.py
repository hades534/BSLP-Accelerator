"""
Phase R8 on Kaggle: the reviewer-proofing runs (NOVELTY_PLAN_README.md).

1. A standard training recipe. Our Adam recipe (the paper's) leaves dense ResNet-20 at 89.65%, while a standard
   ResNet-20 reaches about 91-92%. Rerunning the key rows with SGD (lr 0.1, momentum 0.9, Nesterov, weight
   decay 5e-4, cosine, 200 epochs) shows the gains do not depend on a weak baseline.
2. A second network: ResNet-56 (9 blocks per stage, same channel widths, so the same hardware), same SGD recipe.

    from experiments.run_r8 import run_r8
    run_r8('sgd')       # ResNet-20 + SGD: dense, P0/P1 and N1 + N6 at seeds 43 and 44, and dense ResNet-56
    run_r8('r56')       # ResNet-56 + SGD: P0/P1 and N1 + N6, seed 43

All runs: full training set, test accuracy, block 4 (as R4). Add smoke=True for 2 epochs on random data.
"""

import json
import os
import shutil

import kaggle_runner as kr
from experiments.run_main import rows
from experiments.train_dense import train_dense

SGD = dict(optimizer='sgd', lr=0.1, weight_decay=5e-4, momentum=0.9)
EPOCHS = 200
ROW = rows(4)                                   # the R4 rows, block 4

BATCHES = {
    'sgd': [('dense', 'resnet20', 43), ('R2_p01_frozen', 'resnet20', 43), ('R4_n1n6_shared', 'resnet20', 43),
            ('R2_p01_frozen', 'resnet20', 44), ('R4_n1n6_shared', 'resnet20', 44), ('dense', 'resnet56', 43)],
    'r56': [('R2_p01_frozen', 'resnet56', 43), ('R4_n1n6_shared', 'resnet56', 43)],
}


def _run(row, model, seed, root, epochs):
    name = f"{row}_{model}_sgd_s{seed}"
    cell_dir = os.path.join(root, name)
    os.makedirs(cell_dir, exist_ok=True)
    cfg = kr.cfg
    print(f"\n{'#' * 70}\n# CELL {name}\n{'#' * 70}")
    if row == 'dense':
        kr.configure(model=model, seed=seed, val_split=128 if cfg.fake_data else 0, **SGD)
        _, res = train_dense(cell_dir, epochs)
        return dict(cell=name, model=model, seed=seed, test_acc=res['final_acc'], minutes=None)
    key = next(k for k in ROW if k.startswith(row))
    cfg.export_dir = os.path.join(cell_dir, 'export')
    cfg.checkpoint_dir = os.path.join(cell_dir, 'checkpoints')
    s = kr.run_all(protocol='train_time', epochs=epochs, cleanup=False, seed=seed, model=model,
                   val_split=128 if cfg.fake_data else 0, **SGD, **ROW[key])
    for keep in ('run_summary.json', 'resnet20_kahp_final.pth'):
        shutil.copy(os.path.join(cfg.export_dir, keep), cell_dir)
    shutil.rmtree(cfg.export_dir)
    shutil.rmtree(cfg.checkpoint_dir)
    return dict(cell=name, model=model, seed=seed, test_acc=s['final_acc'], w8a8=s.get('acc_w8a8'),
                bn_recal=s.get('acc_bn_recal_fp32_diag'), index_reduction_pct=s.get('index_reduction_pct'),
                minutes=s['total_minutes'])


def run_r8(batch, smoke=False):
    name = f"r8_{batch}" + ('_smoke' if smoke else '')
    root = os.path.join(kr.BASE_DIR, name)
    os.makedirs(root, exist_ok=True)
    results = []
    for row, model, seed in BATCHES[batch]:
        results.append(_run(row, model, seed, root, 2 if smoke else EPOCHS))
        with open(os.path.join(root, 'r8_summary.json'), 'w') as f:      # survives a later failure
            json.dump(results, f, indent=1)
    kr.configure()

    zip_path = shutil.make_archive(os.path.join(kr.BASE_DIR, name), 'zip', kr.BASE_DIR, name)
    print(f"\n{'Cell':36s} {'Test':>7s} {'W8A8':>7s} {'Index red.':>10s}")
    for r in results:
        w8 = f"{r['w8a8']:>6.2f}%" if r.get('w8a8') is not None else '      -'
        ix = f"{r['index_reduction_pct']:>9.1f}%" if r.get('index_reduction_pct') is not None else '         -'
        print(f"{r['cell']:36s} {r['test_acc']:>6.2f}% {w8} {ix}")
    print(f"\nBATCH {batch} {'SMOKE TEST ' if smoke else ''}COMPLETE: {zip_path}")
    return results
