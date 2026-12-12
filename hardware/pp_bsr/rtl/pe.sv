/*
 * Processing Element (PE) for HSA Systolic Array
 * 
 * Per paper Fig. 7(a): Each PE has a weight register, a multiplier,
 * and an adder. Weight-stationary (WS) dataflow.
 *
 * Key addition from paper: xvalid signal
 *   - When xvalid=0, multiplier inputs are forced to zero via AND gate
 *   - This skips redundant multiplications within IFM rows
 *   - xvalid2 = xvalid1 delayed by 1 cycle
 *   - xvalid3 = xvalid2 delayed by 1 cycle (delay chain)
 *
 * Bit-widths:
 *   - Weights:      8-bit signed (INT8)
 *   - Activations:  8-bit signed (INT8)
 *   - Partial Sums: 32-bit signed
 *
 * FPGA mapping: the multiply-add (psum_in + w*a) and its output register map
 * onto one DSP48E2 (use_dsp). The reset is synchronous because DSP48E2
 * internal registers do not support an asynchronous reset.
 */

`timescale 1ns / 1ps

(* use_dsp = "yes" *)
module pe #(
    parameter DATA_WIDTH = 8,
    parameter PSUM_WIDTH = 32
)(
    input  logic                       clk,
    input  logic                       rst_n,
    
    // Control signals
    input  logic                       load_weight,  // Load weight into register
    input  logic                       enable,       // Enable MAC computation
    input  logic                       clear,        // Clear accumulator
    input  logic                       xvalid,       // Valid element indicator (paper Sec IV-B4)
    input  logic                       wkeep,        // Weight kept by the index (N:M bit in 1x1 mode; 1 for 3x3),
                                                     // registered together with the weight (load_weight)
    
    // Data inputs
    input  logic signed [DATA_WIDTH-1:0]  weight_in,
    input  logic signed [DATA_WIDTH-1:0]  act_in,       // Activation from sline (after LS)
    input  logic signed [PSUM_WIDTH-1:0]  psum_in,      // Partial sum from PE above
    
    // Data outputs
    output logic signed [DATA_WIDTH-1:0]  act_out,      // Activation pass-through (1-cycle delayed)
    output logic signed [PSUM_WIDTH-1:0]  psum_out,     // Partial sum output
    output logic                          xvalid_out    // Delayed xvalid for next PE
);

    // ── Internal Registers ──────────────────────────────────────────────
    logic signed [DATA_WIDTH-1:0]  weight_reg;
    logic signed [DATA_WIDTH-1:0]  act_reg;
    logic signed [PSUM_WIDTH-1:0]  psum_reg;
    logic                          xvalid_reg;       // 1-cycle delay for xvalid chain
    logic                          keep_reg;         // index bit that belongs to weight_reg
    
    // ── Gated MAC (paper: AND gate forces inputs to zero when xvalid=0) ──
    logic signed [DATA_WIDTH-1:0]  gated_weight;
    logic signed [DATA_WIDTH-1:0]  gated_act;
    logic signed [2*DATA_WIDTH-1:0] mult_result;
    
    // AND gate: suppress the multiplication when the element is not needed
    // (xvalid=0) or the weight is pruned by the index (wkeep=0)
    logic mac_en;
    assign mac_en       = xvalid & keep_reg;
    assign gated_weight = mac_en ? weight_reg : '0;
    assign gated_act    = mac_en ? act_in     : '0;
    assign mult_result  = gated_weight * gated_act;
    
    // ── Sequential Logic (synchronous reset, see header) ────────────────
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            weight_reg <= '0;
            keep_reg   <= 1'b0;
            act_reg    <= '0;
            psum_reg   <= '0;
            xvalid_reg <= 1'b0;
        end
        else begin
            // Weight loading (chained: update1 → delay → update2 → delay → update3)
            if (load_weight) begin
                weight_reg <= weight_in;
                keep_reg   <= wkeep;
            end
            
            // xvalid delay chain: each PE delays xvalid by 1 cycle
            xvalid_reg <= xvalid;
            
            // Activation latching and MAC
            if (enable) begin
                act_reg  <= act_in;
                psum_reg <= psum_in + mult_result;
            end
            
            if (clear && !enable) begin
                psum_reg <= '0;
            end
        end
    end
    
    // ── Output Assignments ──────────────────────────────────────────────
    assign act_out    = act_reg;
    assign psum_out   = psum_reg;
    assign xvalid_out = xvalid_reg;  // Delayed xvalid → feeds next PE

endmodule
