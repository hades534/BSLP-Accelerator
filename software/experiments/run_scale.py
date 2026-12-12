"""
Scalability runs (11 Dec 2026): a larger array (NL = 8) and a deeper network (ResNet-56).

1. NL = 8 (the HSA paper's own ZCU102 build). In N1 + N6 the NL kernels of one tile share a pattern code, so
   NL = 8 means blocks of 8 kernels. Row R4 (N1 + N6) is rerun with block 8, seeds 43-45, with exactly the main
   table recipe (experiments/run_main.py: Adam, 300 epochs, train-time, full training set). The HSA baseline (R2)
   does not depend on NL, so the main-table R2 is the comparison.
2. ResNet-56 (same channel widths, so the same hardware): R2 (HSA) and R4 (N1 + N6), block 4, seed 43, with the
   R8 SGD recipe (experiments/run_r8.py: SGD lr 0.1, momentum 0.9, wd 5e-4, cosine, 200 epochs), the same recipe
   as the dense ResNet-56 result we already have (93.88%).

Same setup as the main table (option B shortcuts). Last-epoch and best-epoch accuracy are both saved. Our existing
code and results are not modified: this module only imports them.

Kaggle, "GPU T4 x2": one notebook, two workers in parallel, one per GPU (about 7 h).

    from run_scale import launch
    launch()

Local check (CPU, random data, 2 epochs per cell):  python run_scale.py smoke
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

SGD = dict(optimizer='sgd', lr=0.1, weight_decay=5e-4, momentum=0.9)       # as experiments/run_r8.py
# kind: 'r56' = ResNet-56, block 4, SGD 200 epochs | 'b8' = ResNet-20, block 8, main recipe (Adam 300 epochs)
RECIPE = {'r56': dict(model='resnet56', block=4, epochs=200, opt=SGD),
          'b8':  dict(model='resnet20', block=8, epochs=300, opt={})}

# The two long ResNet-56 runs first, one per GPU, then the three block-8 seeds.
PLAN = [[('r56', 'R2_p01_frozen', 43), ('b8', 'R4_n1n6_shared', 43), ('b8', 'R4_n1n6_shared', 45)],
        [('r56', 'R4_n1n6_shared', 43), ('b8', 'R4_n1n6_shared', 44)]]


def _name(kind, row, seed):
    return f"{kind}_{row}_s{seed}"


def _run_cell(kind, row, seed, root, smoke):
    import kaggle_runner as kr
    from experiments.run_main import rows
    rc = RECIPE[kind]
    cfg = kr.cfg
    name = _name(kind, row, seed)
    cell_dir = os.path.join(root, name)
    os.makedirs(cell_dir, exist_ok=True)
    print(f"\n{'#' * 70}\n# CELL {name}: {rc['model']}, block {rc['block']}, {rc['epochs']} epochs\n{'#' * 70}",
          flush=True)
    cfg.export_dir = os.path.join(cell_dir, 'export')
    cfg.checkpoint_dir = os.path.join(cell_dir, 'checkpoints')
    s = kr.run_all(protocol='train_time', epochs=2 if smoke else rc['epochs'], cleanup=False, seed=seed,
                   model=rc['model'], val_split=128 if cfg.fake_data else 0, **rc['opt'], **rows(rc['block'])[row])
    for keep in ('run_summary.json', 'resnet20_kahp_final.pth'):
        shutil.copy(os.path.join(cfg.export_dir, keep), cell_dir)
    shutil.rmtree(cfg.export_dir)
    shutil.rmtree(cfg.checkpoint_dir)
    return dict(cell=name, kind=kind, model=rc['model'], block=rc['block'], row=row, seed=seed,
                final_acc=s['final_acc'], best_acc=s.get('best_epoch_acc'), w8a8=s.get('acc_w8a8'),
                bn_recal=s.get('acc_bn_recal_fp32_diag'), index_reduction_pct=s.get('index_reduction_pct'),
                minutes=s['total_minutes'])


def run_worker(worker, root, smoke=False):
    """Run one worker's cells in order; the summary is rewritten after each cell, so it survives a stop."""
    if smoke:
        import kaggle_runner as kr
        kr.cfg.fake_data = True
    out = os.path.join(root, f'summary_w{worker}.json')
    results = []
    for kind, row, seed in PLAN[worker]:
        try:
            results.append(_run_cell(kind, row, seed, root, smoke))
        except Exception as e:                                   # keep going: one failure must not lose the rest
            print(f"CELL FAILED {_name(kind, row, seed)}: {e!r}", flush=True)
            results.append(dict(cell=_name(kind, row, seed), kind=kind, row=row, seed=seed, error=repr(e)))
        with open(out, 'w') as f:
            json.dump(results, f, indent=1)
    print(f"WORKER {worker} DONE", flush=True)


def _print_table(root):
    res = []
    for name in sorted(os.listdir(root)):
        if name.startswith('summary_') and name.endswith('.json'):
            with open(os.path.join(root, name)) as f:
                res += json.load(f)
    print(f"\n{'Cell':32s} {'Last':>7s} {'Best':>7s} {'W8A8':>7s} {'Min':>5s}")
    for r in res:
        if 'error' in r:
            print(f"{r['cell']:32s} FAILED: {r['error'][:60]}")
        else:
            w8 = f"{r['w8a8']:6.2f}%" if r.get('w8a8') is not None else '      -'
            best = f"{r['best_acc']:6.2f}%" if r.get('best_acc') is not None else '      -'
            print(f"{r['cell']:32s} {r['final_acc']:6.2f}% {best} {w8} {r['minutes']:5.0f}")


def launch(smoke=False, poll_minutes=10):
    """Start the two workers in parallel, wait for both, then zip the results."""
    import torch
    import kaggle_runner as kr
    ngpu = torch.cuda.device_count()
    name = 'scale' + ('_smoke' if smoke else '')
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
                f"from run_scale import run_worker; run_worker({w}, {root!r}, smoke={smoke})")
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
    print(f"\nSCALE RUNS COMPLETE: {zip_path}", flush=True)
    return zip_path


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'smoke':
    launch(smoke=True)
