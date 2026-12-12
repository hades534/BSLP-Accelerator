## HSA accelerator — timing constraint for synthesis / implementation
## Paper Sec. IV-D: accelerator clocked at 200 MHz on the Xilinx ZCU102 (xczu9eg-ffvb1156-2-e).
## Used by synthesis and implementation only; behavioral simulation ignores it.
## Synthesize hsa_top out of context (see vivado/README.md), so no pin locations are needed.

create_clock -period 5.000 -name clk [get_ports clk]
