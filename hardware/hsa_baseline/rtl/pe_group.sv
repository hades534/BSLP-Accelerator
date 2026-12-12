/*
 * PE Group for HSA Accelerator (paper Fig. 7(a), Sec. IV-B2 to IV-B6)
 *
 *   - 3 PEs in a 1-D weight-stationary systolic chain: PE1 -> PE2 -> PE3.
 *   - PE_k holds w_k. For 3x3 kernels, w_k is the retained weight in kernel
 *     COLUMN k (paper Fig. 4 storage order):
 *        P0: w1=(0,0) w2=(1,1) w3=(2,2)      P1: w1=(2,0) w2=(1,1) w3=(0,2)
 *   - A Line Switch (LS) in front of the group routes the kernel row that
 *     holds w_k onto sline_k (P1 swaps aline1 and aline3).
 *
 * Timing, 3x3 mode (all slines stream padded IFM element x at cycle x):
 *     cycle x   : PE1 adds w1 * r1[x]      (xvalid1 = window starting at x is needed)
 *     cycle x+1 : PE2 adds w2 * r2[x+1]    (xvalid2 = xvalid1 delayed 1 cycle)
 *     cycle x+2 : PE3 adds w3 * r3[x+2]    (xvalid3 = xvalid2 delayed 1 cycle)
 *     cycle x+3 : psum_out = sum_k w_k * r_k[x+k]  (one output of the window at x)
 *   The one-cycle psum hop between PEs supplies the kernel-column offset, so no
 *   input delays are needed.
 *
 * Timing, 1x1 mode (paper Sec. IV-B5, Fig. 7(c)): the group computes three 1x1
 * kernels (three input channels) and adds them. sline2 and sline3 are delayed
 * by 1 and 2 cycles so that all three products belong to the same position x:
 *     psum_out(x+3) = w1*c1[x] + w2*c2[x] + w3*c3[x]
 *
 * Weight update: update2 = update1 delayed 1 cycle, update3 = update2 delayed 1
 * cycle (paper Sec. IV-B6). Indices travel with the weights: each PE registers
 * its keep bit with its weight, and the pattern bit that drives the Line Switch
 * is registered with update3. The weight / index lines may therefore change
 * (prefetch of the next tile) once update3 has been issued; the first window
 * of the new weights may enter xvalid1 two cycles after update1.
 * wkeep[k]: index gating. It is the N:M keep bit in 1x1 mode and all ones for 3x3.
 */

`timescale 1ns / 1ps

module pe_group #(
    parameter DATA_WIDTH = 8,
    parameter PSUM_WIDTH = 32
)(
    input  logic                       clk,
    input  logic                       rst_n,

    // Control
    input  logic                       enable,
    input  logic                       clear,
    input  logic                       update_weight,  // update1; chained to PE2/PE3
    input  logic                       xvalid1,        // valid signal for PE1
    input  logic                       pattern_idx,    // 0=P0, 1=P1 -> LS (keep 0 in 1x1 mode)
    input  logic                       mode_1x1,       // 1: stagger sline2/sline3 by 1/2 cycles
    input  logic [2:0]                 wkeep,          // per-PE index gate (bit k-1 -> PE_k)

    // Weight lines (held stable during the 3-cycle chained update)
    input  logic signed [DATA_WIDTH-1:0]  w1,
    input  logic signed [DATA_WIDTH-1:0]  w2,
    input  logic signed [DATA_WIDTH-1:0]  w3,

    // IFM rows from the buffer (before the Line Switch)
    input  logic signed [DATA_WIDTH-1:0]  aline1,
    input  logic signed [DATA_WIDTH-1:0]  aline2,
    input  logic signed [DATA_WIDTH-1:0]  aline3,

    // Partial sum from PE3
    output logic signed [PSUM_WIDTH-1:0]  psum_out
);

    // ── Chained weight update ───────────────────────────────────────────
    logic update1, update2, update3;
    assign update1 = update_weight;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            update2 <= 1'b0;
            update3 <= 1'b0;
        end else begin
            update2 <= update1;
            update3 <= update2;
        end
    end

    // ── Line Switch (pattern bit registered with the last weight update) ─
    logic pattern_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)       pattern_q <= 1'b0;
        else if (update3) pattern_q <= pattern_idx;
    end

    logic signed [DATA_WIDTH-1:0] sline1, sline2, sline3;
    line_switch #(.DATA_WIDTH(DATA_WIDTH)) ls_inst (
        .pattern_idx (pattern_q),
        .aline1      (aline1),
        .aline2      (aline2),
        .aline3      (aline3),
        .sline1      (sline1),
        .sline2      (sline2),
        .sline3      (sline3)
    );

    // ── 1x1 mode: staggered reads for PE2 (1 cycle) and PE3 (2 cycles) ──
    logic signed [DATA_WIDTH-1:0] s2_d1, s3_d1, s3_d2;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_d1 <= '0;
            s3_d1 <= '0;
            s3_d2 <= '0;
        end else if (enable) begin
            s2_d1 <= sline2;
            s3_d1 <= sline3;
            s3_d2 <= s3_d1;
        end
    end

    logic signed [DATA_WIDTH-1:0] a_pe1, a_pe2, a_pe3;
    assign a_pe1 = sline1;
    assign a_pe2 = mode_1x1 ? s2_d1 : sline2;
    assign a_pe3 = mode_1x1 ? s3_d2 : sline3;

    // ── PE chain ────────────────────────────────────────────────────────
    logic signed [PSUM_WIDTH-1:0]  psum_12, psum_23;
    logic                          xv_12, xv_23;

    pe #(.DATA_WIDTH(DATA_WIDTH), .PSUM_WIDTH(PSUM_WIDTH)) pe1 (
        .clk(clk), .rst_n(rst_n),
        .load_weight(update1), .enable(enable), .clear(clear),
        .xvalid(xvalid1), .wkeep(wkeep[0]),
        .weight_in(w1), .act_in(a_pe1), .psum_in({PSUM_WIDTH{1'b0}}),
        .act_out(), .psum_out(psum_12), .xvalid_out(xv_12)
    );

    pe #(.DATA_WIDTH(DATA_WIDTH), .PSUM_WIDTH(PSUM_WIDTH)) pe2 (
        .clk(clk), .rst_n(rst_n),
        .load_weight(update2), .enable(enable), .clear(clear),
        .xvalid(xv_12), .wkeep(wkeep[1]),
        .weight_in(w2), .act_in(a_pe2), .psum_in(psum_12),
        .act_out(), .psum_out(psum_23), .xvalid_out(xv_23)
    );

    pe #(.DATA_WIDTH(DATA_WIDTH), .PSUM_WIDTH(PSUM_WIDTH)) pe3 (
        .clk(clk), .rst_n(rst_n),
        .load_weight(update3), .enable(enable), .clear(clear),
        .xvalid(xv_23), .wkeep(wkeep[2]),
        .weight_in(w3), .act_in(a_pe3), .psum_in(psum_23),
        .act_out(), .psum_out(psum_out), .xvalid_out()
    );

endmodule
