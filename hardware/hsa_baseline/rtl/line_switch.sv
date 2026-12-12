/*
 * Line Switch (LS) Module for HSA Accelerator
 *
 * Per paper Fig. 7(a-b), Section IV-B3:
 *   - Inserted before each PE group
 *   - Switches IFM rows on aline1 and aline3 based on pattern index
 *   - Pattern index 1'b0 (P0): pass rows unchanged
 *   - Pattern index 1'b1 (P1): swap aline1 ↔ aline3
 *   - aline2 always passes through unchanged (center row)
 *
 *   Inputs:  aline1, aline2, aline3 (from IFM buffer)
 *   Outputs: sline1, sline2, sline3 (to PE group)
 *
 * This enables both P0 (main diagonal) and P1 (anti-diagonal) patterns
 * with fixed weight positions in the systolic array.
 */

`timescale 1ns / 1ps

module line_switch #(
    parameter DATA_WIDTH = 8
)(
    input  logic                          pattern_idx,  // 0=P0, 1=P1 (1-bit)
    
    // Input IFM row elements (from buffer)
    input  logic signed [DATA_WIDTH-1:0]  aline1,       // Top row element
    input  logic signed [DATA_WIDTH-1:0]  aline2,       // Middle row element
    input  logic signed [DATA_WIDTH-1:0]  aline3,       // Bottom row element
    
    // Output to PE group (after switching)
    output logic signed [DATA_WIDTH-1:0]  sline1,       // → PE1 (w1)
    output logic signed [DATA_WIDTH-1:0]  sline2,       // → PE2 (w2)
    output logic signed [DATA_WIDTH-1:0]  sline3        // → PE3 (w3)
);

    // Paper Fig. 7(b):
    //   P0 (index=0): sline1=aline1, sline2=aline2, sline3=aline3
    //   P1 (index=1): sline1=aline3, sline2=aline2, sline3=aline1
    
    always_comb begin
        sline2 = aline2;  // Center row always passes through
        
        if (pattern_idx == 1'b0) begin
            // P0: main diagonal — no swap
            sline1 = aline1;
            sline3 = aline3;
        end
        else begin
            // P1: anti-diagonal — swap top and bottom rows
            sline1 = aline3;
            sline3 = aline1;
        end
    end

endmodule
