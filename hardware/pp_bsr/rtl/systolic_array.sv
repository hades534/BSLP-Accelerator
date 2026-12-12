/*
 * PE Core for HSA Accelerator (paper Fig. 5, Sec. IV-A), with N1 + N6
 *
 *   PE Core -> NG Line Switches -> broadcast -> NL PE Lines -> NG PE Groups -> 3 PEs
 *   NL lines compute NL output channels in parallel. The IFM rows are
 *   broadcast to every line, while weights and keep bits are point-to-point.
 *   Overall parallelism: 3 * NG * NL multipliers.
 *
 * N6: the NL kernels that read one input lane in a tile share a pattern code (the
 * trained model guarantees it), so lane g has ONE six-route Line Switch in front of
 * the broadcast instead of one per PE group: NG switches instead of NL * NG. The
 * code is registered with update3, the cycle the PE groups registered their pattern
 * bit before, so the timing contract of pe_group.sv is unchanged. In 1x1 mode the
 * code must be 0 (identity).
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
    input  logic [NG*3-1:0]                   pattern_idx,   // 3-bit code of lane g at [g*3 +: 3]
    input  logic [NL*NG*3-1:0]                wkeep,         // bit (l*NG + g)*3 + k
    input  logic [NL*NG*3*DATA_WIDTH-1:0]     weights,       // element (l*NG + g)*3 + k
    input  logic [NG*3*DATA_WIDTH-1:0]        ifm_rows,      // element g*3 + r (aline), before the switches

    // One result per PE line (output channel): element l
    output logic [NL*PSUM_WIDTH-1:0]          results,
    output logic [NL-1:0]                     results_valid
);

    // ── Lane pattern codes, registered with update3 (update_weight delayed 2 cycles) ─
    logic update2, update3;
    logic [2:0] code_q [NG];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            update2 <= 1'b0;
            update3 <= 1'b0;
            for (int g = 0; g < NG; g++) code_q[g] <= 3'd0;
        end else begin
            update2 <= update_weight;
            update3 <= update2;
            if (update3)
                for (int g = 0; g < NG; g++) code_q[g] <= pattern_idx[g*3 +: 3];
        end
    end

    // ── One Line Switch per input lane, in front of the broadcast ──────
    logic [NG*3*DATA_WIDTH-1:0] routed_rows;

    genvar g, l;
    generate
        for (g = 0; g < NG; g++) begin : gen_ls
            line_switch #(.DATA_WIDTH(DATA_WIDTH)) ls_inst (
                .pattern_idx (code_q[g]),
                .aline1      (ifm_rows[(g*3+0)*DATA_WIDTH +: DATA_WIDTH]),
                .aline2      (ifm_rows[(g*3+1)*DATA_WIDTH +: DATA_WIDTH]),
                .aline3      (ifm_rows[(g*3+2)*DATA_WIDTH +: DATA_WIDTH]),
                .sline1      (routed_rows[(g*3+0)*DATA_WIDTH +: DATA_WIDTH]),
                .sline2      (routed_rows[(g*3+1)*DATA_WIDTH +: DATA_WIDTH]),
                .sline3      (routed_rows[(g*3+2)*DATA_WIDTH +: DATA_WIDTH])
            );
        end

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
                .wkeep        (wkeep[l*NG*3 +: NG*3]),
                .weights      (weights[l*NG*3*DATA_WIDTH +: NG*3*DATA_WIDTH]),
                .ifm_rows     (routed_rows),
                .line_result  (results[l*PSUM_WIDTH +: PSUM_WIDTH]),
                .result_valid (results_valid[l])
            );
        end
    endgenerate

endmodule
