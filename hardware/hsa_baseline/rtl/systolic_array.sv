/*
 * PE Core for HSA Accelerator (paper Fig. 5, Sec. IV-A)
 *
 *   PE Core -> NL PE Lines -> NG PE Groups -> (LS + 3 PEs)
 *   NL lines compute NL output channels in parallel. The IFM rows are
 *   broadcast to every line, while weights and indices are point-to-point.
 *   Overall parallelism: 3 * NG * NL multipliers.
 *
 * Paper hardware configuration: NG=4, NL=8. Default here: NG=4, NL=4.
 */

`timescale 1ns / 1ps

module systolic_array #(
    parameter NL         = 4,
    parameter NG         = 4,
    parameter DATA_WIDTH = 8,
    parameter PSUM_WIDTH = 32
)(
    input  logic                       clk,
    input  logic                       rst_n,

    // Control (broadcast)
    input  logic                       enable,
    input  logic                       clear,
    input  logic                       update_weight,
    input  logic                       xvalid1,
    input  logic                       mode_1x1,

    // Flat buses. Line l owns slice l of each point-to-point bus.
    input  logic [NL*NG-1:0]                  pattern_idx,   // bit l*NG + g
    input  logic [NL*NG*3-1:0]                wkeep,         // bit (l*NG + g)*3 + k
    input  logic [NL*NG*3*DATA_WIDTH-1:0]     weights,       // element (l*NG + g)*3 + k
    input  logic [NG*3*DATA_WIDTH-1:0]        ifm_rows,      // element g*3 + r, broadcast to all lines

    // One result per PE line (output channel): element l
    output logic [NL*PSUM_WIDTH-1:0]          results,
    output logic [NL-1:0]                     results_valid
);

    genvar l;
    generate
        for (l = 0; l < NL; l++) begin : gen_pe_line
            pe_line #(
                .NG         (NG),
                .DATA_WIDTH (DATA_WIDTH),
                .PSUM_WIDTH (PSUM_WIDTH)
            ) line_inst (
                .clk          (clk),
                .rst_n        (rst_n),
                .enable       (enable),
                .clear        (clear),
                .update_weight(update_weight),
                .xvalid1      (xvalid1),
                .mode_1x1     (mode_1x1),
                .pattern_idx  (pattern_idx[l*NG +: NG]),
                .wkeep        (wkeep[l*NG*3 +: NG*3]),
                .weights      (weights[l*NG*3*DATA_WIDTH +: NG*3*DATA_WIDTH]),
                .ifm_rows     (ifm_rows),
                .line_result  (results[l*PSUM_WIDTH +: PSUM_WIDTH]),
                .result_valid (results_valid[l])
            );
        end
    endgenerate

endmodule
