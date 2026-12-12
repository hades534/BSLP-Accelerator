"""
Phase R4 main accuracy table on Kaggle (NOVELTY_PLAN_README.md, "Decision after R3").

Seeds 43, 44, 45 (never used for tuning), full training set (no validation split), train-time,
300 epochs. Settings are fixed by the Phase 3 / R2 / R3 pilots and are not changed after seeing
test accuracy.

    from experiments.run_main import run_main
    run_main('a', block=8)       # rows 1-5, seed 43   (about 9 h)
    run_main('b', block=8)       # rows 1-5, seed 44
    run_main('c', block=8)       # rows 1-5, seed 45
    run_main('d', block=8)       # row 6, seeds 43-45

`block` is the block size of the shared rows (4-6). It must equal the NL of the hardware build used in
Vivado / Genus: 8 for the paper's NL = 8 core, 4 for NL = 4. Use the same value for every batch.
Add smoke=True for 2 epochs per cell on random data (local check only).
"""

import json
import os
import shutil

import kaggle_runner as kr

FREEZE_AT = 0.9
EPOCHS = 300
SEEDS = (43, 44, 45)


def rows(block):
    """The six rows of the main table."""
    frozen = dict(bp='mf', freeze_at=FREEZE_AT)
    pieces = dict(frozen, patterns=6, selector='pieces', block_size=block, lanes=4)
    return {
        'R1_p01_l1_mb': dict(patterns=2, selector='l1', bp='mb'),            # paper's method (Alg. 1), our code
        'R2_p01_frozen': dict(frozen, patterns=2, selector='frozen'),        # fair baseline: same tail and rule
        'R3_n1_kernel': dict(frozen, patterns=6, selector='frozen'),         # N1: own pattern per kernel
        'R4_n1n6_shared': dict(pieces, max_pieces=1),                        # N1 + N6: main result
        'R5_n7_d23': dict(pieces, piece_budget=2 / 3),                       # N7, 0.68x passes
        'R6_n7_d43': dict(pieces, piece_budget=4 / 3),                       # N7, 1.32x passes
    }


BATCHES = {'a': [(r, 43) for r in range(5)],
           'b': [(r, 44) for r in range(5)],
           'c': [(r, 45) for r in range(5)],
           'd': [(5, s) for s in SEEDS]}


def _run_cell(name, settings, seed, root, epochs):
    """One run. Keeps the summary and the final checkpoint, as the pilots do."""
    cell_dir = os.path.join(root, name)
    cfg = kr.cfg
    cfg.export_dir = os.path.join(cell_dir, 'export')
    cfg.checkpoint_dir = os.path.join(cell_dir, 'checkpoints')
    print(f"\n{'#' * 70}\n# CELL {name}: seed {seed}, {settings}\n{'#' * 70}")
    s = kr.run_all(protocol='train_time', epochs=epochs, cleanup=False, seed=seed,
                   val_split=128 if cfg.fake_data else 0, **settings)
    for keep in ('run_summary.json', 'resnet20_kahp_final.pth'):
        shutil.copy(os.path.join(cfg.export_dir, keep), cell_dir)
    shutil.rmtree(cfg.export_dir)
    shutil.rmtree(cfg.checkpoint_dir)
    return s


def _row(name, seed, s):
    h = [x for x in s['history'] if x['phase'] != '[D]']
    return dict(cell=name, seed=seed, test_acc=s['final_acc'], w8a8=s.get('acc_w8a8'),
                bn_recal=s.get('acc_bn_recal_fp32_diag'), last10=sum(x['test_acc'] for x in h[-10:]) / len(h[-10:]),
                index_reduction_pct=s.get('index_reduction_pct'), usage=s['pattern_usage'],
                train_acc=h[-1]['train_acc'], minutes=s['total_minutes'])


def run_main(batch, block, smoke=False, cells=None):
    if block not in (4, 8):
        raise ValueError("block must be the NL of the hardware build: 4 or 8")
    plan = cells if cells is not None else BATCHES[batch]
    names = list(rows(block))
    name = f"main_{batch}_b{block}" + ('_smoke' if smoke else '')
    root = os.path.join(kr.BASE_DIR, name)
    os.makedirs(root, exist_ok=True)

    results = []
    for r, seed in plan:
        cell = f"{names[r]}_s{seed}"
        s = _run_cell(cell, rows(block)[names[r]], seed, root, 2 if smoke else EPOCHS)
        results.append(_row(cell, seed, s))
        with open(os.path.join(root, 'main_summary.json'), 'w') as f:      # survives a later failure
            json.dump(results, f, indent=1)
    kr.configure()

    zip_path = shutil.make_archive(os.path.join(kr.BASE_DIR, name), 'zip', kr.BASE_DIR, name)
    print(f"\n{'Cell':26s} {'Test':>7s} {'W8A8':>7s} {'BN rec.':>8s} {'Last10':>7s} {'Index red.':>10s} {'Min':>5s}")
    for r in results:
        print(f"{r['cell']:26s} {r['test_acc']:>6.2f}% {r['w8a8']:>6.2f}% {r['bn_recal']:>7.2f}% "
              f"{r['last10']:>6.2f}% {r['index_reduction_pct']:>9.1f}% {r['minutes']:>5.0f}")
    print(f"\nBATCH {batch} {'SMOKE TEST ' if smoke else ''}COMPLETE: {zip_path}")
    return results
