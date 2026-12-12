"""
Architecture-matched runs (11 Dec 2026): ResNet-20 with option A shortcuts, as the HSA authors used.

Same rows, recipe and settings as the R4 main table (experiments/run_main.py: Adam, lr 1e-3 cosine, batch 256,
wd 1e-4, 300 epochs, train-time, block 4). Only the shortcut type changes. Both the last-epoch accuracy and the
best-epoch accuracy (the authors' reporting) are saved. Our existing code and results are not modified: this module
imports them and swaps in the option A model at run time.

Kaggle, "GPU T4 x2": each notebook runs two workers in parallel, one per GPU.

    from run_arch import launch
    launch('A')        # notebook 1
    launch('B')        # notebook 2

Local check (CPU, random data, 2 epochs per cell):  python run_arch.py smoke
"""

import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOFTWARE = os.path.dirname(HERE)
for p in (SOFTWARE, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

EPOCHS = 300
MODEL = 'resnet20a'

# Two workers per notebook (one per GPU), about 4 runs each (~8-9 h). The core rows (R1, R2, R4) come first.
PLAN = {
    'A': [[('R1_p01_l1_mb', 43), ('R2_p01_frozen', 43), ('R4_n1n6_shared', 43), ('R1_p01_l1_mb', 44)],
          [('R2_p01_frozen', 44), ('R4_n1n6_shared', 44), ('R6_n7_d43', 43), ('R5_n7_d23', 43)]],
    'B': [[('R1_p01_l1_mb', 45), ('R2_p01_frozen', 45), ('R4_n1n6_shared', 45), ('dense', 43)],
          [('R6_n7_d43', 44), ('R5_n7_d23', 44), ('R6_n7_d43', 45), ('R5_n7_d23', 45)]],
}


def _patch():
    """Use the option A builder everywhere our code builds a model."""
    import kaggle_runner as kr
    import experiments.train_dense as td
    from resnet20_a import build_model
    kr.build_model = build_model
    td.build_model = build_model
    return kr


def _run_cell(row, seed, root, epochs):
    kr = _patch()
    from experiments.run_main import rows
    from experiments.train_dense import train_dense
    cfg = kr.cfg
    name = f"{row}_{MODEL}_s{seed}"
    cell_dir = os.path.join(root, name)
    os.makedirs(cell_dir, exist_ok=True)
    print(f"\n{'#' * 70}\n# CELL {name}\n{'#' * 70}", flush=True)
    t0 = time.time()
    if row == 'dense':
        kr.configure(model=MODEL, seed=seed, val_split=128 if cfg.fake_data else 0)
        _, res = train_dense(cell_dir, epochs)
        return dict(cell=name, row=row, seed=seed, final_acc=res['final_acc'], best_acc=res['best_epoch_acc'],
                    minutes=(time.time() - t0) / 60)
    cfg.export_dir = os.path.join(cell_dir, 'export')
    cfg.checkpoint_dir = os.path.join(cell_dir, 'checkpoints')
    s = kr.run_all(protocol='train_time', epochs=epochs, cleanup=False, seed=seed, model=MODEL,
                   val_split=128 if cfg.fake_data else 0, **rows(4)[row])
    for keep in ('run_summary.json', 'resnet20_kahp_final.pth'):
        shutil.copy(os.path.join(cfg.export_dir, keep), cell_dir)
    shutil.rmtree(cfg.export_dir)
    shutil.rmtree(cfg.checkpoint_dir)
    return dict(cell=name, row=row, seed=seed, final_acc=s['final_acc'], best_acc=s['best_epoch_acc'],
                w8a8=s.get('acc_w8a8'), bn_recal=s.get('acc_bn_recal_fp32_diag'),
                index_reduction_pct=s.get('index_reduction_pct'), minutes=s['total_minutes'])


def run_worker(notebook, worker, root, smoke=False):
    """Run one worker's cells in order; the summary is rewritten after each cell, so it survives a stop."""
    if smoke:
        import kaggle_runner as kr
        kr.cfg.fake_data = True
    out = os.path.join(root, f'summary_{notebook}_w{worker}.json')
    results = []
    for row, seed in PLAN[notebook][worker]:
        try:
            results.append(_run_cell(row, seed, root, 2 if smoke else EPOCHS))
        except Exception as e:                                   # keep going: one failure must not lose the rest
            print(f"CELL FAILED {row} s{seed}: {e!r}", flush=True)
            results.append(dict(cell=f"{row}_{MODEL}_s{seed}", row=row, seed=seed, error=repr(e)))
        with open(out, 'w') as f:
            json.dump(results, f, indent=1)
    print(f"WORKER {notebook}{worker} DONE", flush=True)


def _print_table(root):
    rows = []
    for name in sorted(os.listdir(root)):
        if name.startswith('summary_') and name.endswith('.json'):
            with open(os.path.join(root, name)) as f:
                rows += json.load(f)
    print(f"\n{'Cell':36s} {'Last':>7s} {'Best':>7s} {'W8A8':>7s} {'Min':>5s}")
    for r in rows:
        if 'error' in r:
            print(f"{r['cell']:36s} FAILED: {r['error'][:60]}")
        else:
            w8 = f"{r['w8a8']:6.2f}%" if r.get('w8a8') is not None else '      -'
            print(f"{r['cell']:36s} {r['final_acc']:6.2f}% {r['best_acc']:6.2f}% {w8} {r['minutes']:5.0f}")


def launch(notebook, smoke=False, poll_minutes=10):
    """Start the two workers of `notebook` ('A' or 'B') in parallel, wait for both, then zip the results."""
    import torch
    import kaggle_runner as kr
    ngpu = torch.cuda.device_count()
    name = f"arch_{notebook}" + ('_smoke' if smoke else '')
    root = os.path.join(kr.BASE_DIR, name)
    os.makedirs(root, exist_ok=True)
    print(f"GPUs: {ngpu}. Results in {root}", flush=True)
    if ngpu < 2 and not smoke:
        print("WARNING: fewer than 2 GPUs. Choose 'GPU T4 x2' in the notebook settings, or this takes twice as "
              "long (both workers share one GPU).", flush=True)
    procs = []
    for w in range(2):
        env = dict(os.environ)
        if ngpu > 0:
            env['CUDA_VISIBLE_DEVICES'] = str(w % ngpu)
        code = (f"import sys; sys.path.insert(0, {HERE!r}); sys.path.insert(0, {SOFTWARE!r}); "
                f"from run_arch import run_worker; run_worker({notebook!r}, {w}, {root!r}, smoke={smoke})")
        log = open(os.path.join(root, f'worker{w}.log'), 'w')
        procs.append((subprocess.Popen([sys.executable, '-u', '-c', code], stdout=log, stderr=subprocess.STDOUT,
                                       env=env, cwd=kr.BASE_DIR), log))
        time.sleep(20)                                           # let the first worker load CIFAR-10 first
    t0 = time.time()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(5 if smoke else poll_minutes * 60)
        for w in range(2):
            with open(os.path.join(root, f'worker{w}.log'), errors='replace') as f:
                lines = [ln.rstrip() for ln in f if ln.strip()]
            cells = [ln for ln in lines if ln.startswith('# CELL')]
            print(f"[{(time.time() - t0) / 3600:4.1f} h] worker {w}: {cells[-1] if cells else 'starting'} | "
                  f"{lines[-1][:110] if lines else ''}", flush=True)
    for p, log in procs:
        log.close()
    _print_table(root)
    zip_path = shutil.make_archive(os.path.join(kr.BASE_DIR, name), 'zip', kr.BASE_DIR, name)
    print(f"\nNOTEBOOK {notebook} COMPLETE: {zip_path}", flush=True)
    return zip_path


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'smoke':
    launch(sys.argv[2] if len(sys.argv) > 2 else 'A', smoke=True)
