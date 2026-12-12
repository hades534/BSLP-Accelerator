/*
 * PE Line for HSA Accelerator (paper Fig. 5, Sec. IV-A)
 *
 *   - NG PE groups work on NG input channels (3x3 mode) or 3*NG input
 *     channels (1x1 mode) for ONE output channel.
 *   - The line adder sums the NG group partial sums. It is combinational, so
 *     line_result is valid in the same cycle as the PE3 outputs (see the
 *     pe_group timing note).
 *   - All groups share xvalid1 and are synchronized (balanced workload), so one
 *     valid pipeline in the top level describes every group.
 */

`timescale 1ns / 1ps

module pe_line #(
    parameter NG         = 4,
    parameter DATA_WIDTH = 8,
    parameter PSUM_WIDTH = 32
)(
    input  logic                       clk,
    input  logic                       rst_n,

    // Control (broadcast to all PE groups)
    input  logic                       enable,
    input  logic                       clear,
    input  logic                       update_weight,
    input  logic                       xvalid1,
    input  logic                       mode_1x1,

    // Flat buses (portable across simulators). Element (g, k) is at index g*3 + k.
    input  logic [NG-1:0]                  pattern_idx,   // bit g -> group g
    input  logic [NG*3-1:0]                wkeep,         // keep bit of PE k in group g
    input  logic [NG*3*DATA_WIDTH-1:0]     weights,       // w_k of group g
    input  logic [NG*3*DATA_WIDTH-1:0]     ifm_rows,      // aline_k of group g (broadcast)

    // Line adder output
    output logic signed [PSUM_WIDTH-1:0]  line_result,
    output logic                          result_valid
);

    logic signed [PSUM_WIDTH-1:0] group_psum [NG];

    genvar g;
    generate
        for (g = 0; g < NG; g++) begin : gen_pe_group
            pe_group #(
                .DATA_WIDTH(DATA_WIDTH),
                .PSUM_WIDTH(PSUM_WIDTH)
            ) pg_inst (
                .clk          (clk),
                .rst_n        (rst_n),
                .enable       (enable),
                .clear        (clear),
                .update_weight(update_weight),
                .xvalid1      (xvalid1),
                .pattern_idx  (pattern_idx[g]),
                .mode_1x1     (mode_1x1),
                .wkeep        (wkeep[g*3 +: 3]),
                .w1           (weights [(g*3+0)*DATA_WIDTH +: DATA_WIDTH]),
                .w2           (weights [(g*3+1)*DATA_WIDTH +: DATA_WIDTH]),
                .w3           (weights [(g*3+2)*DATA_WIDTH +: DATA_WIDTH]),
                .aline1       (ifm_rows[(g*3+0)*DATA_WIDTH +: DATA_WIDTH]),
                .aline2       (ifm_rows[(g*3+1)*DATA_WIDTH +: DATA_WIDTH]),
                .aline3       (ifm_rows[(g*3+2)*DATA_WIDTH +: DATA_WIDTH]),
                .psum_out     (group_psum[g])
            );
        end
    endgenerate

    // ── Line adder ──────────────────────────────────────────────────────
    logic signed [PSUM_WIDTH-1:0] group_sum;
    always_comb begin
        group_sum = '0;
        for (int i = 0; i < NG; i++)
            group_sum = group_sum + group_psum[i];
    end

    assign line_result  = group_sum;
    assign result_valid = 1'b1;   // validity is tracked by the xvalid pipeline in hsa_top

endmodule
