/*
 * Line Switch (LS) for the HSA accelerator, six-pattern version (N1)
 *
 * The paper's LS (Fig. 7(a-b)) swaps aline1 and aline3 for P1. N1 lets a kernel use
 * any of the six patterns that keep one weight in every row and every column, so the
 * LS becomes a 3x3 crossbar: PE_k reads the kernel row that holds its weight w_k
 * (kernel column k). One 3:1 mux per output line.
 *
 *   code | sline1 (PE1) | sline2 (PE2) | sline3 (PE3)
 *   0 P0 |    aline1    |    aline2    |    aline3      identity (also 1x1 mode)
 *   1 P1 |    aline3    |    aline2    |    aline1
 *   2 P2 |    aline1    |    aline3    |    aline2
 *   3 P3 |    aline2    |    aline1    |    aline3
 *   4 P4 |    aline2    |    aline3    |    aline1
 *   5 P5 |    aline3    |    aline1    |    aline2
 *   6, 7 |  reserved: route as P0
 *
 * Must match LS_ROUTES in software/golden/hsa_golden.py.
 *
 * N6: the switch sits in front of the input broadcast (systolic_array.sv), one per
 * input lane, and all PE lines of a tile share its output.
 */

`timescale 1ns / 1ps

module line_switch #(
    parameter DATA_WIDTH = 8
)(
    input  logic [2:0]                    pattern_idx,  // pattern code 0-5 (P0-P5)

    // Input IFM row elements (from buffer)
    input  logic signed [DATA_WIDTH-1:0]  aline1,       // Top row element
    input  logic signed [DATA_WIDTH-1:0]  aline2,       // Middle row element
    input  logic signed [DATA_WIDTH-1:0]  aline3,       // Bottom row element

    // Output to the PE groups (after switching)
    output logic signed [DATA_WIDTH-1:0]  sline1,       // → PE1 (w1)
    output logic signed [DATA_WIDTH-1:0]  sline2,       // → PE2 (w2)
    output logic signed [DATA_WIDTH-1:0]  sline3        // → PE3 (w3)
);

    // Row select per PE: 0 = aline1, 1 = aline2, 2 = aline3
    logic [1:0] r1, r2, r3;

    always_comb begin
        case (pattern_idx)
            3'd1:    begin r1 = 2'd2; r2 = 2'd1; r3 = 2'd0; end
            3'd2:    begin r1 = 2'd0; r2 = 2'd2; r3 = 2'd1; end
            3'd3:    begin r1 = 2'd1; r2 = 2'd0; r3 = 2'd2; end
            3'd4:    begin r1 = 2'd1; r2 = 2'd2; r3 = 2'd0; end
            3'd5:    begin r1 = 2'd2; r2 = 2'd0; r3 = 2'd1; end
            default: begin r1 = 2'd0; r2 = 2'd1; r3 = 2'd2; end
        endcase
    end

    // One 3:1 mux per output line
    always_comb begin
        case (r1)
            2'd0:    sline1 = aline1;
            2'd1:    sline1 = aline2;
            default: sline1 = aline3;
        endcase
        case (r2)
            2'd0:    sline2 = aline1;
            2'd1:    sline2 = aline2;
            default: sline2 = aline3;
        endcase
        case (r3)
            2'd0:    sline3 = aline1;
            2'd1:    sline3 = aline2;
            default: sline3 = aline3;
        endcase
    end

endmodule
