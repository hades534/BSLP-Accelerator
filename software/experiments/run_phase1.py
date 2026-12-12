"""
Phase 1 on Kaggle: Steps 1.1 to 1.4, then a zip of the results.

    from experiments.run_phase1 import run_phase1
    run_phase1(r7_ckpt, smoke=True)    # 1 epoch each, to check the setup
    run_phase1(r7_ckpt)                # the real run, about 2 h on a T4

Each step's JSON is written as soon as the step ends.
"""

import os
import shutil

import kaggle_runner as kr
from experiments.flip_rate import flip_rate
from experiments.frozen_finetune import frozen_finetune
from experiments.premise_check import premise_check
from experiments.train_dense import train_dense


def run_phase1(r7_checkpoint, smoke=False):
    name = 'phase1_smoke' if smoke else 'phase1'
    out_dir = os.path.join(kr.BASE_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    frozen = frozen_finetune(r7_checkpoint, out_dir, epochs=1 if smoke else 30)
    flips = flip_rate(out_dir, epochs=1 if smoke else 10)
    dense_path, dense = train_dense(out_dir, epochs=1 if smoke else 300)
    premise = premise_check(dense_path, out_dir)

    zip_path = shutil.make_archive(os.path.join(kr.BASE_DIR, name), 'zip', kr.BASE_DIR, name)
    print(f"\nPHASE 1 {'SMOKE TEST ' if smoke else ''}COMPLETE: {zip_path}")
    print(f"  Frozen masks: {frozen['start_acc']:.2f}% -> {frozen['final_acc']:.2f}% "
          f"(BN only {frozen['bn_only_acc']:.2f}%)")
    print(f"  Last epoch flips: per step {flips['history'][-1]['step_flip_mean']:.4f}, "
          f"at least once {flips['history'][-1]['ever_flipped']:.3f}, "
          f"start vs end {flips['history'][-1]['epoch_flip']:.3f}")
    print(f"  Dense: {dense['final_acc']:.2f}%")
    print(f"  l1 share kept: {premise['l1_share_kept']}")
    return dict(frozen=frozen, flips=flips, dense=dense, premise=premise)
