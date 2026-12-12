# Results

Raw outputs behind every table of the paper. Run and design names follow the code; see
[Naming in the code](../README.md#naming-in-the-code).

## Accuracy (`accuracy/`)

Each run folder holds a `run_summary.json` with the following fields:

| Field | Meaning |
|---|---|
| `final_acc` | test accuracy after the last epoch |
| `best_epoch_acc` | best test accuracy over all epochs |
| `acc_w8a8` | INT8 weights and activations |
| `index_reduction_pct` | index reduction |
| `history` | full per-epoch history |

| Folder | Paper | Content |
|---|---|---|
| `main_adam/main_{a,b,c}_b4/` | Table I | Rows R1–R5 for seeds 43, 44, 45 (Adam, 300 epochs, block 4) |
| `main_adam/main_d_b4/` | Table I | Row R6 (LSP 4/3), seeds 43–45 |
| `sgd/` | Table III | ResNet-20 with SGD (R2, R4, seeds 43–44) and dense ResNet-20 / ResNet-56 references |
| `scalability/b8_*` | Table III | PP + BSR with blocks of 8 (N<sub>L</sub> = 8), seeds 43–45 |
| `scalability/r56_*` | Table III | ResNet-56 with SGD: HSA + ST and PP + BSR + ST, seed 43 |
| `zero_padding_shortcuts/arch_{A,B}/` | Table III | All rows with zero-padding shortcuts (model `resnet20a`), seeds 43–45, and the dense reference |

Each batch also has a summary file: `main_summary.json`, `r8_summary.json` or `summary_*.json`.

## Hardware (`hardware/`)

All hardware results use N<sub>L</sub> = N<sub>G</sub> = 4 at 200 MHz.

| Folder | Paper | Content |
|---|---|---|
| `network_cycles/` | Tables II and IV | Whole-network RTL cycles, latency, energy, GOPS and GOPS/W per design; every layer bit-exact (`bitexact: true`) |
| `vivado/{hsa,pp_bsr,lsp}/` | Tables II and IV | Vivado 2022.2 post-route reports for XCZU7EV: utilization (flat and hierarchical), timing and vectorless power |
| `genus/<design>_<top>_slow_5.0ns_hier/` | Table II | Cadence Genus 21.10, GPDK045 slow corner, hierarchy preserved: area (flat and hierarchical), power, timing and QoR |

In the Genus folder names:
- **Design:** `baseline` = HSA, `n6` = PP + BSR, `novelty` = PP + BSR + LSP.
- **Top:** `systolic_array` = PE core, `hsa_top` = whole accelerator with memories reduced to a few words.

Host names and local paths have been removed from the tool reports.
