<div align="center">

# BSLP-Accelerator

### Broadcast-Shared Latin-Square Patterns for Accurate and Energy-Scalable Sparse CNN Accelerators

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![RTL](https://img.shields.io/badge/RTL-SystemVerilog-orange.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)

*Anonymous repository accompanying a double-blind submission.*

</div>

---

## Overview

Pattern-based hybrid pruning lets a systolic array execute sparse convolutions with a balanced workload and a compact
index. The HSA accelerator realizes this with a three-PE group per kernel and a small line switch (LS) that routes
input rows to the PEs, but it restricts every 3×3 kernel to two diagonal patterns.

This repository contains the complete implementation of four extensions that build on that architecture while
keeping its PEs, dataflow and cycle count:

| Contribution | Idea | Hardware effect |
|---|---|---|
| **PP**: permutation patterns | The full-rank patterns a three-PE group can execute are exactly the six 3×3 permutation matrices | The LS becomes a 3:1 row multiplexer per PE |
| **BSR**: broadcast-shared routing | The N<sub>L</sub> kernels that read one broadcast share one pattern | One six-way LS per input lane, in front of the broadcast: N<sub>G</sub> switches instead of N<sub>L</sub>·N<sub>G</sub>, and 0.75 index bit per kernel |
| **ST**: stabilized training | Patterns are reselected every step and frozen for the final 10% of training | None (training only) |
| **LSP**: Latin-square pieces | The six patterns form two orthogonal Latin squares, so every kernel is the exact sum of three executable pieces; a block keeps 0–3 of them | A per-lane job expander and pass table; one array serves any density |

## Architecture

<p align="center">
  <img src="docs/architecture.png" alt="End-to-end architecture of the proposed accelerator" width="100%">
</p>

<p align="center"><em>End-to-end architecture. Orange: new in this work (PP + BSR). Dashed blue: Latin-square pieces
extension (LSP). Grey: retained from HSA.</em></p>

## Key results

ResNet-20 on CIFAR-10, three seeds (mean ± standard deviation); hardware at N<sub>L</sub> = N<sub>G</sub> = 4 and 200 MHz.

| Design | Accuracy, final epoch (%) | Accuracy, best epoch (%) | Gain over HSA | Index reduction | Cycles per image | FPGA energy per image |
|---|---|---|---|---|---|---|
| HSA (its training schedule) | 84.60 ± 0.35 | 84.60 ± 0.35 | – | 88.0% | 357,706 | 1.247 mJ |
| HSA + ST | 86.75 ± 0.37 | 86.89 ± 0.36 | +2.14 | 88.0% | 357,706 | 1.247 mJ |
| **PP + BSR + ST** | **87.92 ± 0.38** | **88.02 ± 0.31** | **+3.32** | **90.8%** | **357,706** | **1.250 mJ** |
| LSP, budget 2/3 | 86.32 ± 0.08 | 86.54 ± 0.15 | +1.72 | 88.0% | 258,699 (−27.7%) | **0.924 mJ (−25.9%)** |
| **LSP, budget 4/3** | **89.41 ± 0.09** | **89.48 ± 0.14** | **+4.81** | 88.0% | 470,816 | 1.681 mJ |

Dense (unpruned) ResNet-20 reaches 89.65% with the same Adam recipe and 92.61% with SGD.

**Hardware cost of PP + BSR:**
- **Cycles, DSPs and block RAM:** identical to HSA.
- **FPGA PE core** (XCZU7EV, post-route): smaller, 993 against 1,037 LUTs and 546 against 741 flip-flops.
- **45 nm ASIC** (Cadence Genus, GPDK045): +0.03% PE-core area at identical power, and 4.9% lower power for the whole accelerator.

**Hardware cost of LSP**, over PP + BSR (one bitstream serves every budget):
- **FPGA:** +565 LUTs, +5 DSPs for per-lane IFM address arithmetic, and +2 BRAM for the per-lane pass tables (4 × 1024 × 9 bit).
- **45 nm ASIC:** +6.4% logic area (+6.6% over HSA), excluding the pass tables.

**What LSP at budget 2/3 buys:** 27.7% fewer cycles, 38% more throughput and 25.9% less energy per image. Its accuracy is 1.72 points above HSA and within 0.42 points of HSA + ST.

**Scalability and robustness:**

| Setting | Seeds | Reference | Reference acc. (%) | PP + BSR + ST (%) | Gain |
|---|---|---|---|---|---|
| N<sub>L</sub> = 8 (blocks of 8), ResNet-20 | 3 | HSA | 84.60 | 87.48 ± 0.18 | +2.87 |
| ResNet-20, SGD | 2 | HSA + ST | 88.58 | 89.70 ± 0.30 | +1.12 |
| ResNet-56, SGD | 1 | HSA + ST | 91.01 | 92.83 | +1.82 |
| Zero-padding shortcuts (HSA's network variant) | 3 | HSA | 82.76 | 87.67 ± 0.24 | +4.91 |

**Comparison with other FPGA accelerators:**
- **Fair metrics:** GOPS/DSP and the same-array gain. LSP at budget 2/3 reaches 1.03 GOPS/DSP, the highest among the compared designs, and raises the HSA architecture from 65.5 to 88.4 GOPS/W.
- **Absolute GOPS/W** is below HSA's reported 93.18. That figure is measured on VGG-16 with a larger array, while our 4 × 4 array spreads the device's 0.593 W static power over fewer MACs on ResNet-20.

Every number above can be traced to the files in [`results/`](results/).

## Repository structure

```
BSLP-Accelerator/
├── software/                   PyTorch training, pruning and export
│   ├── kaggle_runner.py        training driver: train → prune → export (.mem) → INT8 checks
│   ├── pruning/                KAHP pruning, pattern sets, Latin-square piece selection
│   ├── models/                 ResNet-20 / ResNet-56 (CIFAR-10)
│   ├── golden/                 bit-accurate golden model and RTL test-vector generators
│   ├── experiments/            scripts for every table (main, SGD, ResNet-56, N_L = 8, zero-padding)
│   └── tests/                  unit tests for patterns, pruning and pieces
├── hardware/                   SystemVerilog RTL, testbenches and test vectors
│   ├── hsa_baseline/           HSA (diagonal patterns, LS per PE group)
│   ├── pp_bsr/                 PP + BSR (six-way LS per lane, 3-bit block codes)
│   ├── lsp/                    PP + BSR + LSP (job expander, pass table)
│   └── measure_network.py      whole-network cycle counts, bit-exact against the golden model
├── synthesis/
│   ├── vivado/                 FPGA constraints (XCZU7EV, 200 MHz)
│   └── genus/                  Cadence Genus scripts (45 nm, hierarchy preserved, N_L = 4 and 8)
├── results/                    raw outputs behind every table (training runs, Vivado and Genus reports)
└── docs/                       architecture figure (PNG, PDF and TikZ source)
```

## Getting started

### Requirements

| Purpose | Requirement |
|---|---|
| Training | Python 3.10+, PyTorch 2.x and torchvision (`pip install -r requirements.txt`); a CUDA GPU is recommended. CIFAR-10 is downloaded automatically, or found under `/kaggle/input` when run on Kaggle |
| RTL simulation | [Icarus Verilog](https://steveicarus.github.io/iverilog/) 12 or newer |
| FPGA | AMD Vivado 2022.2 |
| ASIC | Cadence Genus 21.10 and the Cadence GPDK045 standard-cell library (licensed, not included) |

### 1. Train and export

Run from the repository root:

```bash
# Main table (Adam, 300 epochs), block 4, one batch per seed: a = 43, b = 44, c = 45, d = LSP 4/3 for all seeds
python -c "import sys; sys.path.insert(0, 'software'); from experiments.run_main import run_main; run_main('a', block=4)"

# SGD recipe (ResNet-20) and ResNet-56
python -c "import sys; sys.path.insert(0, 'software'); from experiments.run_r8 import run_r8; run_r8('sgd')"
python -c "import sys; sys.path.insert(0, 'software'); from experiments.run_r8 import run_r8; run_r8('r56')"

# Zero-padding shortcuts (two notebooks, two GPUs each) and scalability runs (N_L = 8, ResNet-56)
python -c "import sys; sys.path.insert(0, 'software/experiments'); from run_arch import launch; launch('A')"
python -c "import sys; sys.path.insert(0, 'software/experiments'); from run_scale import launch; launch()"

# Quick functional check on random data (CPU, 2 epochs per run)
python software/experiments/run_arch.py smoke A
```

Each run writes a `run_summary.json` with the accuracy at the final and best epoch, the W8A8 accuracy and the index
reduction.

### 2. Verify the RTL

```bash
python hardware/hsa_baseline/run_rtl_tests.py   # HSA
python hardware/pp_bsr/run_rtl_tests.py         # PP + BSR
python hardware/lsp/run_rtl_tests.py            # PP + BSR + LSP
```

Each script compiles the PE, PE-core and full-layer testbenches with Icarus Verilog. It then checks every vector
case against the golden model, at N<sub>L</sub> = 4 and N<sub>L</sub> = 8, and must finish with
`ALL RTL TESTS PASSED`. To regenerate vectors from a trained export, use `software/golden/make_vectors.py` (LSP),
`software/golden/make_vectors_n6.py` (PP + BSR) or `hardware/hsa_baseline/golden/make_vectors.py` (HSA).

### 3. Whole-network cycle counts

```bash
python hardware/measure_network.py <baseline|n6|n7> <export directory> <output.json>
```

This runs all 21 convolution layers of ResNet-20 through the selected RTL, checks every output bit-exactly, and
records the cycles. It produces latency, energy, GOPS and GOPS/W when combined with the post-route power.

### 4. FPGA implementation (Vivado)

1. Create an RTL project for part `xczu7ev-ffvc1156-2-e`.
2. Add the six files in `hardware/<design>/rtl/` as design sources, with `hsa_top` as the top module.
   - For LSP, also add Vivado's `xpm_memory_tdpram`, which Vivado provides itself.
3. Add `synthesis/vivado/hsa_top.xdc` (200 MHz, out of context).
4. Run synthesis and implementation, then report utilization, timing and vectorless power.

### 5. ASIC synthesis (Cadence Genus)

```bash
export GPDK045_LIB_DIR=/path/to/gsclib045/timing   # slow_vdd1v0_basicCells.lib and fast_vdd1v0_basicCells.lib
python synthesis/genus/make_kit.py                  # builds synthesis/genus/hsa_genus_kit/ (RTL copies + scripts)
cd synthesis/genus/hsa_genus_kit
HIER=1 ./run_genus.sh all                           # N_L = 4: HSA, PP + BSR, LSP; PE core and whole accelerator
HIER=1 ./run_genus_nl.sh all                        # N_L = 8: HSA and PP + BSR
```

Reports are written to `reports/<design>_<top>_<corner>_<period>ns[_hier][_nl8]/`.

## Naming in the code

The source code predates the paper's terminology. The correspondence is:

| Paper | Code and file names |
|---|---|
| HSA, its training schedule | `R1_p01_l1_mb` (`patterns=2, selector='l1', bp='mb'`) |
| HSA + ST | `R2_p01_frozen` (`selector='frozen', freeze_at=0.9`) |
| PP per kernel + ST | `R3_n1_kernel` (N1) |
| PP + BSR + ST | `R4_n1n6_shared` (N1 + N6; `selector='pieces', max_pieces=1`); RTL `hardware/pp_bsr` |
| LSP, budget 2/3 and 4/3 | `R5_n7_d23`, `R6_n7_d43` (N7; `piece_budget`); RTL `hardware/lsp` |
| Zero-padding shortcuts | model `resnet20a` (`software/experiments/resnet20_a.py`) |
| Pattern families A and B | P0, P4, P5 (even) and P1, P2, P3 (odd) |

## Results

The [`results/`](results/) directory contains the raw outputs behind every table:
- per-run training summaries, with the full per-epoch history;
- whole-network cycle counts;
- post-route Vivado reports;
- hierarchical Genus reports.

[`results/README.md`](results/README.md) maps each file to the paper.

## Citation

A citation entry will be added after the review process.

## License

This project is released under the [MIT License](LICENSE).
