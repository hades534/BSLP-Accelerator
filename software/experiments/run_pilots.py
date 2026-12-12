"""
Phase 3 pilots on Kaggle (NOVELTY_PLAN_README.md). Seed 42, train-time, val_split=5000.
Run the batches in this order, one Kaggle commit each. Each batch's answer feeds the next.

    from experiments.run_pilots import run_pilots
    run_pilots('bp')                                                # A-D, about 7 h
    run_pilots('tune', bp='mf', dense='<path>/resnet20_dense.pth')  # 60-epoch runs, about 2.5 h
    run_pilots('selectors', bp='mf', logit_lr=0.1, noise_schedule=True)   # E-H, about 7 h
    run_pilots('n7', bp='mf')                                       # revised plan R2, about 7 h
    run_pilots('n8', bp='mf')                                       # revised plan R3, about 7 h
    run_pilots('b8', bp='mf')                                       # block 8 for the NL = 8 build, about 6 h

Add smoke=True for 2 epochs per cell. Choices use validation accuracy. Test accuracy is
printed only for the regression cells A and B.
"""

import json
import os
import shutil

import kaggle_runner as kr

FREEZE_AT = 0.9                 # last 30 of 300 epochs, as long as the Phase 1 frozen-mask test
EPOCHS, TUNE_EPOCHS = 300, 60


def _cells(batch, bp, logit_lr, noise_schedule):
    if batch == 'bp':
        return {'A_2_l1_mb': dict(patterns=2, selector='l1', bp='mb'),
                'B_2_l1_mf': dict(patterns=2, selector='l1', bp='mf'),
                'C_6_l1_mb': dict(patterns=6, selector='l1', bp='mb'),
                'D_6_l1_mf': dict(patterns=6, selector='l1', bp='mf')}
    if batch == 'tune':
        learned = dict(patterns=6, selector='learned', bp=bp, freeze_at=FREEZE_AT)
        return {'T_lr0.01_noise': dict(learned, logit_lr=0.01, noise_schedule=True),
                'T_lr0.01_nonoise': dict(learned, logit_lr=0.01, noise_schedule=False),
                'T_lr0.1_noise': dict(learned, logit_lr=0.1, noise_schedule=True),
                'T_lr0.1_nonoise': dict(learned, logit_lr=0.1, noise_schedule=False),
                'T_post_beta5': dict(learned, logit_beta=5.0),
                'T_post_beta20': dict(learned, logit_beta=20.0)}
    if batch == 'selectors':
        tuned = dict(bp=bp, freeze_at=FREEZE_AT)
        learned = dict(tuned, selector='learned', logit_lr=logit_lr, noise_schedule=noise_schedule)
        return {'E_2_learned': dict(learned, patterns=2),
                'F_6_learned': dict(learned, patterns=6),
                'G_6_frozen': dict(tuned, patterns=6, selector='frozen'),
                'H_27_learned': dict(learned, patterns=27)}
    if batch == 'n7':                                   # revised plan, Phase R2
        frozen = dict(bp=bp, freeze_at=FREEZE_AT)
        pieces = dict(frozen, patterns=6, selector='pieces', block_size=4, lanes=4)
        return {'P_2_frozen': dict(frozen, patterns=2, selector='frozen'),
                'S_6_shared': dict(pieces, max_pieces=1),
                'N7_d1': dict(pieces, piece_budget=1.0),
                'N7_d43': dict(pieces, piece_budget=4 / 3)}
    if batch == 'n8':                                   # revised plan, Phase R3; compare with N7_d1, N7_d43 from 'n7'
        frozen = dict(bp=bp, freeze_at=FREEZE_AT)
        pieces = dict(frozen, patterns=6, block_size=4, lanes=4)
        return {'N7_d23': dict(pieces, selector='pieces', piece_budget=2 / 3),
                'N8_nested': dict(pieces, selector='nested', piece_budgets=(2 / 3, 1.0, 4 / 3))}
    if batch == 'b8':                                   # block 8 = NL of the paper's core; compare with block 4
        pieces = dict(bp=bp, freeze_at=FREEZE_AT, patterns=6, selector='pieces', block_size=8, lanes=4)
        return {'S_6_shared_b8': dict(pieces, max_pieces=1),
                'N7_d23_b8': dict(pieces, piece_budget=2 / 3),
                'N7_d43_b8': dict(pieces, piece_budget=4 / 3)}
    raise ValueError(f"Unknown batch: {batch}")


def _run_cell(name, settings, root, epochs, dense):
    """One run. Keeps only the summary and the final checkpoint, since a full export adds about 65 files."""
    cell_dir = os.path.join(root, name)
    cfg = kr.cfg
    cfg.export_dir = os.path.join(cell_dir, 'export')
    cfg.checkpoint_dir = os.path.join(cell_dir, 'checkpoints')
    post = name.startswith('T_post')
    print(f"\n{'#' * 70}\n# CELL {name}: {settings}\n{'#' * 70}")
    s = kr.run_all(protocol='post_train' if post else 'train_time', epochs=epochs, finetune_epochs=epochs,
                   cleanup=False, dense_checkpoint=dense if post else None,
                   val_split=128 if cfg.fake_data else 5000, **settings)
    for keep in ('run_summary.json', 'resnet20_kahp_final.pth'):
        shutil.copy(os.path.join(cfg.export_dir, keep), cell_dir)
    shutil.rmtree(cfg.export_dir)
    shutil.rmtree(cfg.checkpoint_dir)
    return s


def _row(name, s):
    """The numbers the Phase 3 decision needs, from one run's summary. Pieces runs report the
    mean number of pieces per kernel instead of the share on new patterns."""
    usage = s['pattern_usage']
    kernels = sum(usage.values())
    h = [x for x in s['history'] if x['phase'] != '[D]']
    pre = [x for x in h if s['freeze_at'] is None or x['epoch'] <= s['freeze_at'] * len(h)]
    row = dict(cell=name, val_acc=s['final_val_acc'], val_last10=sum(x['val_acc'] for x in h[-10:]) / len(h[-10:]),
               test_acc=s['final_acc'], w8a8=s.get('acc_w8a8'),
               flip_before_tail=pre[-1]['flip'], logit_confidence_before_tail=pre[-1]['logit_confidence'],
               minutes=s['total_minutes'])
    if s.get('pieces'):
        row.update(mean_pieces=sum(int(k[1:]) * v for k, v in usage.items()) / kernels, pieces_usage=usage,
                   index_reduction_pct=s.get('index_reduction_pct'))
        if 'levels' in s:
            row.update(levels=s['levels'], n8_index=s['n8_index'])
    else:
        row['new_pattern_share'] = sum(v for k, v in usage.items() if int(k[1:]) >= 2) / kernels
    return row


def run_pilots(batch, bp=None, logit_lr=None, noise_schedule=None, dense=None, smoke=False):
    if batch != 'bp' and bp not in ('mb', 'mf'):
        raise ValueError("Give bp='mb' or 'mf', chosen from batch 'bp'")
    if batch == 'selectors' and (logit_lr is None or noise_schedule is None):
        raise ValueError("Give logit_lr and noise_schedule, chosen from batch 'tune'")
    if batch == 'tune' and not dense:
        raise ValueError("Give dense=<path to resnet20_dense.pth>")
    name = f"pilots_{batch}" + ('_smoke' if smoke else '')
    root = os.path.join(kr.BASE_DIR, name)
    os.makedirs(root, exist_ok=True)
    epochs = 2 if smoke else (TUNE_EPOCHS if batch == 'tune' else EPOCHS)

    rows = []
    for cell, settings in _cells(batch, bp, logit_lr, noise_schedule).items():
        rows.append(_row(cell, _run_cell(cell, settings, root, epochs, dense)))
        with open(os.path.join(root, 'pilots_summary.json'), 'w') as f:      # survives a later failure
            json.dump(rows, f, indent=1)

    zip_path = shutil.make_archive(os.path.join(kr.BASE_DIR, name), 'zip', kr.BASE_DIR, name)
    print(f"\n{'Cell':20s} {'Val':>7s} {'Val last10':>10s} {'New pat.':>9s} {'Flip':>7s} {'Logit conf.':>11s}"
          f"   (pieces cells: 'New pat.' = mean pieces per kernel)")
    for r in rows:
        new = f"{r['mean_pieces']:>8.3f}p" if 'mean_pieces' in r else f"{r['new_pattern_share']:>8.1%}"
        print(f"{r['cell']:20s} {r['val_acc']:>6.2f}% {r['val_last10']:>9.2f}% {new} "
              f"{r['flip_before_tail']:>7.4f} {r['logit_confidence_before_tail']:>11.3f}")
    for r in rows:
        for lv in r.get('levels', []):
            print(f"  {r['cell']} at budget {lv['budget']:.3f}: val {lv.get('val_acc', float('nan')):.2f}%, "
                  f"test {lv['test_acc']:.2f}%, {lv['mean_pieces']:.3f} pieces/kernel")
        if 'n8_index' in r:
            ix = r['n8_index']
            print(f"  {r['cell']} index: (a) {ix['a_reduction_pct']:.1f}%  (b) {ix['b_reduction_pct']:.1f}% reduction")
    for r in rows:
        if r['cell'][0] in 'AB':
            print(f"  Regression {r['cell']}: test {r['test_acc']:.2f}% "
                  f"(target {'R6 84.43%' if r['cell'][0] == 'A' else 'R5 86.14%'}, on 45,000 training images)")
    print(f"\nBATCH {batch} {'SMOKE TEST ' if smoke else ''}COMPLETE: {zip_path}")
    return rows
