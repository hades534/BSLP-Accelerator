/*
 * HSA Top-Level: controller + buffers + PE core (paper Fig. 5, Sec. IV)
 *
 * Computes one convolution layer, bit-exact with software/golden/hsa_golden.py:
 *     OFM[co][oy][ox] = sum_ci sum_k w * IFM      (int8 x int8 -> int32 accumulation)
 *   3x3 mode : N7 pieces, padding 1, stride 1 or 2. Each (tile of NL output channels, input
 *              channel) has a 4-bit block code: a family (P0 P4 P5 or P1 P2 P3) and which of its
 *              three pieces are kept (0 = skip, all 3 = dense). A piece is an ordinary six-pattern
 *              kernel (N1); the tile's NL kernels share it (N6), so the core has one Line Switch
 *              per input lane, in front of the broadcast. One piece per block is N1 + N6
 *   1x1 mode : N:M-pruned kernels, padding 0, stride 1 or 2
 * Post-processing (BN/ReLU/requantization) is not part of this module.
 *
 * Dataflow (weight-stationary). Tiles are visited in the order
 *     1x1: for co_base in 0, NL, ...:  for ci_base in 0, 3*NG, ...
 *     3x3: for co_base in 0, NL, ...:  for pass p in 0 .. P(tile)-1
 * In a 3x3 pass, lane g runs the p-th job of its own job list: one piece (input channel + route)
 * of the tile's blocks on lane g (channels g, g+NG, ...), in channel order and, within a block,
 * in bit order. P(tile) = the longest list (at least 1); shorter lanes idle (weights 0).
 *
 *   Job expander   : 3x3 only, at layer start. Reads the block codes (one bank per lane, so the
 *                    lanes scan in parallel) and writes each lane's job list into the pass
 *                    table (channel / NG, route), plus P(tile) and the jobs per lane and tile.
 *                    The other engines start when it is done.
 *
 * Three engines run concurrently (Phase 5, v2):
 *
 *   Weight fetcher : reads the NL*NG*3 weights + indices of the NEXT tile into the
 *                    weight stage while the current tile computes (prefetch).
 *   Row loader     : copies IFM rows from the IFM banks into a circular line buffer
 *                    of NS row slots per lane (distributed RAM), running ahead of
 *                    the streamer by up to NS rows, across tile boundaries. Two
 *                    consecutive rows are copied in parallel when possible (both
 *                    BRAM ports read during compute; the host writes only when idle).
 *                    Each "job" is one row: 3x3 -> padded row y = j-1 (rows outside
 *                    the image become a zero flag, no copy); 1x1 -> channel group k,
 *                    row oy*s. For 1x1 stride 2 only the even columns are copied.
 *   Streamer       : for each output row, waits until its 3 rows are loaded, then
 *                    streams them element by element into the PE core. Rows follow
 *                    each other back to back; a tile switch costs 3 cycles (chained
 *                    weight update, paper Sec. IV-B6).
 *
 * Output side: every streamed position carries its OFM address, first-tile flag and
 * bank mask down a pipeline aligned with the PE latency; the global adder does a
 * read-modify-write into the OFM banks (read at X+2, write at X+3).
 *
 * Lane mapping (all IFM reads for lane g come from IFM bank g = channel % NG):
 *   3x3: group g of every line <- the channel of lane g's job in this pass, slot r <- padded
 *        row oy*s + r - 1
 *   1x1: group g, PE k          <- channel ci_base + NG*k + g, row oy*s
 *
 * Memory layouts (host-visible):
 *   weights : 3x3 w[((q*NL + l)*NG + g)*3 + k] = weight in kernel column k of the piece that lane g
 *             runs on line l in global pass q (0 for an idle lane); arranged by the host for NL
 *             1x1 w[co*Ci + ci]         = weight (0 if pruned)
 *   index   : p[co*Ci + ci] = N:M keep bit (1x1 only)
 *   codes   : 4-bit block code (3x3 only) per (tile, input channel), written with its tile and
 *             channel; stored in bank channel%NG
 *   IFM     : written by (channel, y, x); stored in bank channel%NG at
 *             ((channel/NG)*H + y)*W + x
 *   OFM     : read by (channel, oy, ox); bank channel%NL at ((channel/NL)*Ho + oy)*Wo + ox
 */

`timescale 1ns / 1ps

module hsa_top #(
    parameter NL         = 4,        // PE lines   (output channels in parallel), power of 2
    parameter NG         = 4,        // PE groups per line (input lanes), power of 2
    parameter DATA_WIDTH = 8,
    parameter PSUM_WIDTH = 32,
    parameter MAXW       = 32,       // max IFM width (line-buffer row length), power of 2
    parameter IFM_DEPTH  = 4096,     // per IFM bank
    parameter OUT_DEPTH  = 4096,     // per OFM bank
    parameter W_DEPTH    = 16384,
    parameter P_DEPTH    = 4096,
    // N7 tables, sized like the other memories for ResNet-20/56 on CIFAR-10 (at most 64 channels):
    parameter MAXT       = 16,       // max tiles of NL output channels per layer (64 / NL)
    parameter MAXCPL     = 16,       // max input channels per lane (64 / NG)
    parameter Q_DEPTH    = 1024      // max passes per layer (pass table depth; dense 64x64 needs 768)
)(
    input  logic                         clk,
    input  logic                         rst_n,

    // ── Host control ────────────────────────────────────────────────
    input  logic                         start,
    output logic                         done,       // sticky until next start
    output logic                         busy,

    // Layer configuration (sampled at start)
    input  logic                         cfg_mode_1x1,
    input  logic                         cfg_stride2,
    input  logic [7:0]                   cfg_c_out,
    input  logic [7:0]                   cfg_c_in,
    input  logic [5:0]                   cfg_h,
    input  logic [5:0]                   cfg_w,

    // ── Host memory interface ───────────────────────────────────────
    input  logic                         ext_wmem_wr_en,
    input  logic [13:0]                  ext_wmem_addr,
    input  logic signed [DATA_WIDTH-1:0] ext_wmem_data,

    input  logic                         ext_pmem_wr_en,
    input  logic [11:0]                  ext_pmem_addr,
    input  logic                         ext_pmem_data,

    input  logic                         ext_cmem_wr_en,
    input  logic [7:0]                   ext_cmem_tile,      // tile of NL output channels
    input  logic [7:0]                   ext_cmem_ch,        // input channel
    input  logic [3:0]                   ext_cmem_data,      // N7 block code

    input  logic                         ext_amem_wr_en,
    input  logic [7:0]                   ext_amem_ch,
    input  logic [5:0]                   ext_amem_y,
    input  logic [5:0]                   ext_amem_x,
    input  logic signed [DATA_WIDTH-1:0] ext_amem_data,

    input  logic                         ext_omem_rd_en,     // data valid 2 cycles later
    input  logic [7:0]                   ext_omem_ch,
    input  logic [5:0]                   ext_omem_y,
    input  logic [5:0]                   ext_omem_x,
    output logic signed [PSUM_WIDTH-1:0] ext_omem_data,

    // ── Status ──────────────────────────────────────────────────────
    output logic [3:0]                   dbg_state,
    output logic [31:0]                  dbg_cycle_count
);

    localparam int LG_NG = $clog2(NG);
    localparam int LG_NL = $clog2(NL);
    localparam int NW    = NL * NG * 3;          // weights per tile
    localparam int NS    = 8;                    // line-buffer row slots per lane
    localparam int LG_NS = 3;
    localparam int XW    = $clog2(MAXW);

    // ═════════════════════════════════════════════════════════════════
    // Configuration registers
    // ═════════════════════════════════════════════════════════════════
    logic        mode1x1, s2;
    logic [7:0]  Co, Ci, ci_step, J;             // J = row jobs per tile
    logic [6:0]  H, W, Ho, Wo, SL, LL;           // SL = stream length, LL = load length
    logic [11:0] HW, HoWo;

    logic [6:0]  cfg_ho, cfg_wo;
    assign cfg_ho = cfg_stride2 ? (({1'b0, cfg_h} - 7'd1) >> 1) + 7'd1 : {1'b0, cfg_h};
    assign cfg_wo = cfg_stride2 ? (({1'b0, cfg_w} - 7'd1) >> 1) + 7'd1 : {1'b0, cfg_w};

    logic layer_start;
    assign layer_start = start && !busy;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mode1x1 <= 1'b0; s2 <= 1'b0; Co <= '0; Ci <= '0; ci_step <= '0; J <= '0;
            H <= '0; W <= '0; Ho <= '0; Wo <= '0; SL <= '0; LL <= '0; HW <= '0; HoWo <= '0;
        end else if (layer_start) begin
            mode1x1 <= cfg_mode_1x1;
            s2      <= cfg_stride2;
            Co      <= cfg_c_out;
            Ci      <= cfg_c_in;
            H       <= {1'b0, cfg_h};
            W       <= {1'b0, cfg_w};
            Ho      <= cfg_ho;
            Wo      <= cfg_wo;
            HW      <= 12'(cfg_h * cfg_w);
            HoWo    <= 12'(cfg_ho * cfg_wo);
            SL      <= cfg_mode_1x1 ? cfg_wo : {1'b0, cfg_w} + 7'd2;
            LL      <= cfg_mode_1x1 ? cfg_wo : {1'b0, cfg_w};
            ci_step <= cfg_mode_1x1 ? 8'(3 * NG) : 8'(NG);
            J       <= cfg_mode_1x1 ? 8'(3 * cfg_ho)
                                    : (cfg_stride2 ? 8'(2 * cfg_ho + 1) : 8'(cfg_ho + 2));
        end
    end

    // Pass counts written by the job expander (3x3): P(tile), and jobs per (tile, lane).
    // One word per tile, {jobs on lane NG-1, ..., jobs on lane 0, P(tile)}, 8 bits each. A 1-D array with
    // one synchronous write and asynchronous reads maps to distributed RAM (LUTRAM), not flip-flops.
    logic [8*(NG+1)-1:0] tile_mem [MAXT];

    // Tile order helpers. In 3x3 mode `ci` is the pass index p within the output tile.
    function automatic logic last_tile(input logic [7:0] co, input logic [7:0] ci);
        if (mode1x1)
            return ({1'b0, ci} + {1'b0, ci_step} >= {1'b0, Ci}) && ({1'b0, co} + 9'(NL) >= {1'b0, Co});
        return ({1'b0, ci} + 9'd1 >= {1'b0, tile_mem[co >> LG_NL][7:0]}) && ({1'b0, co} + 9'(NL) >= {1'b0, Co});
    endfunction

    function automatic logic [15:0] next_tile(input logic [7:0] co, input logic [7:0] ci);
        if (mode1x1) begin
            if ({1'b0, ci} + {1'b0, ci_step} < {1'b0, Ci}) return {co, 8'(ci + ci_step)};
            else                                          return {8'(co + NL), 8'd0};
        end
        if ({1'b0, ci} + 9'd1 < {1'b0, tile_mem[co >> LG_NL][7:0]}) return {co, 8'(ci + 8'd1)};
        else                                                  return {8'(co + NL), 8'd0};
    endfunction

    function automatic int ifm_addr(input int c, input int y, input int x, input int h, input int w);
        return ((c >> LG_NG) * h + y) * w + x;
    endfunction

    function automatic int ofm_addr(input int co, input int oy, input int ox, input int ho, input int wo);
        return ((co >> LG_NL) * ho + oy) * wo + ox;
    endfunction

    // ═════════════════════════════════════════════════════════════════
    // Streamer state (declared first: the other engines depend on it)
    // ═════════════════════════════════════════════════════════════════
    typedef enum logic [2:0] {
        S_IDLE    = 3'd0,
        S_WAITW   = 3'd1,     // wait for the weight stage of this tile
        S_UPD     = 3'd2,     // update1 (chained weight + index update)
        S_WAITROW = 3'd3,     // wait for the 3 rows of the next output row
        S_STREAM  = 3'd4,
        S_FLUSH   = 3'd5,     // let the last outputs reach the OFM
        S_DONE    = 3'd6
    } sstate_t;
    sstate_t sst;

    logic [7:0]  st_co, st_ci;
    logic [6:0]  st_oy, xp;
    logic [15:0] st_g0, st_gb;            // global job index of the tile's first row / of the current row
    logic [11:0] st_orow;                 // OFM address of (current row, ox = 0)
    logic [NL-1:0] st_mask;               // OFM banks with a real output channel
    logic        st_first;                // first input-channel tile: overwrite instead of accumulate
    logic [2:0]  fcnt;
    logic [31:0] cycle_count;

    assign busy            = (sst != S_IDLE);
    assign dbg_state       = {1'b0, sst};
    assign dbg_cycle_count = cycle_count;

    // ═════════════════════════════════════════════════════════════════
    // N7 job expander (3x3): block codes -> per-lane job lists (pass table)
    // ═════════════════════════════════════════════════════════════════
    typedef enum logic [1:0] {X_IDLE, X_TILE, X_SCAN, X_END} xstate_t;
    xstate_t     xst;
    logic [7:0]  x_t, x_nt;                // current tile, number of tiles
    logic [11:0] x_base;                   // global pass index of the tile's first pass
    logic        x_fin;                    // one-cycle pulse: pass table complete
    logic        eng_start;                // the fetcher and loader start here
    wire  [NG-1:0]   xl_done;
    wire  [NG*8-1:0] xl_j;                 // jobs found so far on lane g in tile x_t, [g*8 +: 8]
    logic [7:0]  x_pmax;

    // Engines: 1x1 starts with the layer, 3x3 once the pass table is ready
    assign eng_start = (layer_start && cfg_mode_1x1) || x_fin;

    always_comb begin
        x_pmax = 8'd1;                                     // at least one pass per tile
        for (int g = 0; g < NG; g++)
            if (xl_j[g*8 +: 8] > x_pmax) x_pmax = xl_j[g*8 +: 8];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            xst <= X_IDLE; x_t <= '0; x_nt <= '0; x_base <= '0; x_fin <= 1'b0;
        end else begin
            x_fin <= 1'b0;
            case (xst)
                X_IDLE: if (layer_start && !cfg_mode_1x1) begin
                    x_t <= '0; x_base <= '0;
                    x_nt <= 8'((cfg_c_out + NL - 1) >> LG_NL);
                    xst <= X_TILE;
                end
                X_TILE: xst <= X_SCAN;                     // lanes reset their scan
                X_SCAN: if (&xl_done) xst <= X_END;
                X_END: begin
                    x_base <= x_base + 12'(x_pmax);
                    if (x_t + 8'd1 == x_nt) begin xst <= X_IDLE; x_fin <= 1'b1; end
                    else begin x_t <= x_t + 8'd1; xst <= X_TILE; end
                end
            endcase
        end
    end

    // Pass-count table write, in its own process without reset so that it maps to distributed RAM
    // (a memory written inside a reset branch becomes flip-flops)
    always_ff @(posedge clk)
        if (xst == X_END) tile_mem[x_t] <= {xl_j, x_pmax};

    // Route of piece b of a family (pruning/patterns.py FAMILIES)
    function automatic logic [2:0] piece_route(input logic fam, input logic [1:0] b);
        if (!fam) return (b == 0) ? 3'd0 : (b == 1) ? 3'd4 : 3'd5;   // family A: P0 P4 P5
        else      return (b == 0) ? 3'd1 : (b == 1) ? 3'd2 : 3'd3;   // family B: P1 P2 P3
    endfunction

    // Per lane: block-code bank, scan state, and pass-table bank.
    // Pass table entry = {channel / NG (6 bits), route (3 bits)}. Port A: expander write /
    // fetcher read (address wf_q); port B: loader read (address ld_q). Reads are registered.
    logic [11:0] wf_q, ld_q;               // global pass index of the fetcher / loader
    wire  [NG*9-1:0] pt_rd_a, pt_rd_b;    // lane g at [g*9 +: 9]

    localparam logic [1:0] XL_RD = 2'd0, XL_LD = 2'd1, XL_PUT = 2'd2, XL_DONE = 2'd3;
    localparam int QW = $clog2(Q_DEPTH);  // pass-table address width: exactly the depth, or Vivado will not
                                          // map the table to block RAM

    genvar xg;
    generate
        for (xg = 0; xg < NG; xg++) begin : g_lane_jobs
            logic [1:0] xls;
            (* ram_style = "distributed" *) logic [3:0] cm [MAXT * MAXCPL];
            logic [3:0] c_rd;
            logic [8:0] rd_a, rd_b;
            logic [5:0] m;                    // channel index within the lane (channel = m*NG + xg)
            logic [2:0] rem;                  // pieces of the current block still to emit
            logic       fam, done;
            logic [7:0] j;                    // jobs found in this tile
            logic [6:0] nlane;                // channels on this lane
            logic [1:0] b;                    // lowest remaining piece
            logic       pt_we;
            logic [QW-1:0] pa;

            assign nlane = (Ci > xg) ? 7'(((Ci - xg - 1) >> LG_NG) + 1) : 7'd0;
            assign b     = rem[0] ? 2'd0 : rem[1] ? 2'd1 : 2'd2;
            assign pt_we = (xls == XL_PUT) && (rem != 0);
            assign pa    = (xst != X_IDLE) ? QW'(x_base + 12'(j)) : wf_q[QW-1:0];
            assign xl_j[xg*8 +: 8]     = j;
            assign xl_done[xg]         = done;
            assign pt_rd_a[xg*9 +: 9]  = rd_a;
            assign pt_rd_b[xg*9 +: 9]  = rd_b;

            always_ff @(posedge clk) begin
                if (ext_cmem_wr_en && (ext_cmem_ch % NG) == xg)
                    cm[ext_cmem_tile * MAXCPL + (ext_cmem_ch >> LG_NG)] <= ext_cmem_data;
                c_rd <= cm[x_t * MAXCPL + m];
            end

            // Pass table: Xilinx XPM true dual-port block RAM (Vivado would not infer block RAM from plain
            // code here). Port A: expander write / fetcher read; port B: loader read. Read latency 1,
            // read-first, as before. Icarus and Genus use hardware/sim/xpm_memory_tdpram_model.sv.
            xpm_memory_tdpram #(
                .ADDR_WIDTH_A(QW), .ADDR_WIDTH_B(QW),
                .BYTE_WRITE_WIDTH_A(9), .BYTE_WRITE_WIDTH_B(9),
                .CLOCKING_MODE("common_clock"), .MEMORY_PRIMITIVE("block"),
                .MEMORY_SIZE(Q_DEPTH * 9),
                .READ_DATA_WIDTH_A(9), .READ_DATA_WIDTH_B(9),
                .READ_LATENCY_A(1), .READ_LATENCY_B(1),
                .WRITE_DATA_WIDTH_A(9), .WRITE_DATA_WIDTH_B(9),
                .WRITE_MODE_A("read_first"), .WRITE_MODE_B("read_first")
            ) pt_ram (
                .sleep(1'b0),
                .clka(clk), .rsta(1'b0), .ena(1'b1), .regcea(1'b1), .wea(pt_we), .addra(pa),
                .dina({m, piece_route(fam, b)}), .injectsbiterra(1'b0), .injectdbiterra(1'b0),
                .douta(rd_a), .sbiterra(), .dbiterra(),
                .clkb(clk), .rstb(1'b0), .enb(1'b1), .regceb(1'b1), .web(1'b0), .addrb(ld_q[QW-1:0]),
                .dinb(9'd0), .injectsbiterrb(1'b0), .injectdbiterrb(1'b0),
                .doutb(rd_b), .sbiterrb(), .dbiterrb()
            );

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    xls <= XL_DONE; m <= '0; rem <= '0; fam <= 1'b0; j <= '0; done <= 1'b1;
                end else if (xst == X_TILE) begin
                    xls <= XL_RD; m <= '0; j <= '0; done <= 1'b0;
                end else begin
                    case (xls)
                        XL_RD:  if (7'(m) >= nlane) begin xls <= XL_DONE; done <= 1'b1; end
                                else xls <= XL_LD;                       // c_rd <= code of channel m
                        XL_LD:  begin rem <= c_rd[2:0]; fam <= c_rd[3]; xls <= XL_PUT; end
                        XL_PUT: begin
                                    if (rem != 0) j <= j + 8'd1;           // emit one piece per cycle
                                    if (rem == 0 || (rem & (rem - 3'd1)) == 0) begin
                                        rem <= '0; m <= m + 6'd1; xls <= XL_RD;
                                    end else
                                        rem <= rem & (rem - 3'd1);
                                end
                        default: ;
                    endcase
                end
            end
        end
    endgenerate

    // ═════════════════════════════════════════════════════════════════
    // Weight fetcher (prefetches the next tile into the weight stage)
    // ═════════════════════════════════════════════════════════════════
    typedef enum logic [1:0] {F_IDLE, F_RUN, F_FULL, F_HOLD} fstate_t;
    fstate_t fst;

    logic [7:0] wf_co, wf_ci, f_idx;
    logic       f_hold;
    logic [7:0] f_l, f_g, f_k;            // decoded fetch position: idx = (l*NG + g)*3 + k

    always_comb begin
        f_k = f_idx % 3;
        f_g = (f_idx / 3) % NG;
        f_l = f_idx / (3 * NG);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fst <= F_IDLE; wf_co <= '0; wf_ci <= '0; f_idx <= '0; f_hold <= 1'b0; wf_q <= '0;
        end else begin
            case (fst)
                F_IDLE: if (eng_start) begin
                    wf_co <= '0; wf_ci <= '0; f_idx <= '0; wf_q <= '0; fst <= F_RUN;
                end
                F_RUN: begin                             // one read per cycle; +1 cycle for the last data
                    f_idx <= f_idx + 1;
                    if (f_idx == NW) fst <= F_FULL;
                end
                F_FULL: if (sst == S_UPD) begin          // stage consumed by update1 at cycle u
                    f_hold <= 1'b0; fst <= F_HOLD;
                end
                F_HOLD: begin                            // keep the stage stable until update3 (u+2)
                    f_hold <= 1'b1;
                    if (f_hold) begin
                        if (last_tile(wf_co, wf_ci)) fst <= F_IDLE;
                        else begin
                            {wf_co, wf_ci} <= next_tile(wf_co, wf_ci);
                            wf_q <= wf_q + 12'd1;
                            f_idx <= '0; fst <= F_RUN;
                        end
                    end
                end
            endcase
        end
    end

    // Weight / index / code memories and the weight stage
    logic signed [DATA_WIDTH-1:0] w_mem [W_DEPTH];
    logic                         p_mem [P_DEPTH];
    logic signed [DATA_WIDTH-1:0] w_rd;
    logic                         p_rd;
    logic [13:0]                  w_ra;
    logic [11:0]                  p_ra;
    logic                         f_valid, f_issue;
    logic                         f_issue_d, f_valid_d;
    logic [7:0]                   f_l_d, f_g_d, f_k_d;

    always_comb begin
        int co, ci;
        co = wf_co + f_l;
        ci = mode1x1 ? (wf_ci + NG * f_k + f_g) : (wf_ci + f_g);
        f_issue = (fst == F_RUN) && (f_idx < NW);
        // 3x3: lane f_g has a job in this pass if p < its job count in the tile
        f_valid = mode1x1 ? ((co < Co) && (ci < Ci))
                          : ((co < Co) && (wf_ci < tile_mem[wf_co >> LG_NL][8 + f_g*8 +: 8]));
        w_ra = '0; p_ra = '0;
        if (f_valid) begin
            w_ra = mode1x1 ? 14'(co * Ci + ci) : 14'(((wf_q * NL + f_l) * NG + f_g) * 3 + f_k);
            p_ra = 12'(co * Ci + ci);
        end
    end

    always_ff @(posedge clk) begin
        if (ext_wmem_wr_en) w_mem[ext_wmem_addr] <= ext_wmem_data;
        if (ext_pmem_wr_en) p_mem[ext_pmem_addr] <= ext_pmem_data;
        w_rd <= w_mem[w_ra];
        p_rd <= p_mem[p_ra];
    end

    logic signed [DATA_WIDTH-1:0] wstage [NL][NG][3];
    logic [2:0]                   cstage [NG];       // lane pattern codes of the tile (N6)
    logic [2:0]                   kstage [NL][NG];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            f_issue_d <= 1'b0; f_valid_d <= 1'b0;
            f_l_d <= '0; f_g_d <= '0; f_k_d <= '0;
            for (int g = 0; g < NG; g++) cstage[g] <= '0;
            for (int l = 0; l < NL; l++) begin
                for (int g = 0; g < NG; g++) begin
                    kstage[l][g] <= '0;
                    for (int k = 0; k < 3; k++) wstage[l][g][k] <= '0;
                end
            end
        end else begin
            f_issue_d <= f_issue;
            f_valid_d <= f_valid;
            f_l_d <= f_l; f_g_d <= f_g; f_k_d <= f_k;
            if (f_issue_d) begin                           // read data arrives one cycle after issue
                wstage[f_l_d][f_g_d][f_k_d] <= f_valid_d ? w_rd : '0;
                if (mode1x1) begin
                    if (f_l_d == 0 && f_k_d == 0) cstage[f_g_d] <= 3'd0;   // LS pass-through in 1x1 mode
                    kstage[f_l_d][f_g_d][f_k_d] <= f_valid_d & p_rd;
                end else begin
                    // the lane's route for this pass, from the pass table (address wf_q)
                    if (f_l_d == 0 && f_k_d == 0) cstage[f_g_d] <= f_valid_d ? pt_rd_a[f_g_d*9 +: 3] : 3'd0;
                    kstage[f_l_d][f_g_d][f_k_d] <= f_valid_d;   // all 3 pattern weights kept
                end
            end
        end
    end

    // ═════════════════════════════════════════════════════════════════
    // Row loader: IFM banks -> circular line buffer
    // ═════════════════════════════════════════════════════════════════
    typedef enum logic [2:0] {L_IDLE, L_SETUP, L_JOB, L_ELEM, L_PT} lstate_t;
    lstate_t lst;

    logic [7:0]  ld_co, ld_ci, ld_j;
    logic [1:0]  ld_k;
    logic [6:0]  ld_oy, ld_i;
    logic [15:0] ld_g;                    // global index of the job being loaded
    logic [15:0] loaded;                  // number of jobs completely written
    logic [11:0] ld_cbhw, ld_addr, ld_addr2;
    logic [11:0] ld_base [NG];            // 3x3: per-lane bank offset of the job's channel
    logic [NG-1:0] ld_lv, ld_lv2;         // lanes with a real channel in this job / the paired job
    logic        ld_pair;                 // this copy handles jobs ld_g and ld_g+1 together
    logic        slot_free, slot2_free, pair_ok, ld_issue, ld_zero, ld_last, ld_job_end, ld_two;
    logic [1:0]  k2;                      // channel group of the next job (1x1)
    logic [6:0]  oy2;                     // output row of the next job (1x1)

    // A job may start when its slot no longer holds a row the streamer needs
    // (st_gb = first row still in use; always st_gb <= ld_g <= st_gb + NS).
    assign slot_free  = 16'(ld_g - st_gb) < NS;
    assign slot2_free = 16'(ld_g + 16'd1 - st_gb) < NS;
    assign k2  = (ld_k == 2) ? 2'd0 : ld_k + 2'd1;
    assign oy2 = (ld_k == 2) ? ld_oy + 7'd1 : ld_oy;
    // Pair with the next job if it is in the same tile, is a real row and its slot is free
    // (3x3: the next job is row y+1 = ld_j, a real row when ld_j < H)
    assign pair_ok = slot2_free && (ld_j + 8'd1 < J) && (mode1x1 || ld_j < H);
    assign ld_two  = ld_pair && !ld_zero;

    always_comb begin
        int y;
        y = int'(ld_j) - 1;
        ld_zero  = (lst == L_JOB) && slot_free && !mode1x1 && (y < 0 || y >= H);
        ld_issue = (lst == L_ELEM) || ld_zero;
        ld_last  = ld_zero || (ld_i == LL - 1);
        ld_job_end = ld_issue && ld_last;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lst <= L_IDLE; ld_co <= '0; ld_ci <= '0; ld_j <= '0; ld_k <= '0; ld_oy <= '0;
            ld_i <= '0; ld_g <= '0; ld_cbhw <= '0; ld_addr <= '0; ld_addr2 <= '0;
            ld_lv <= '0; ld_lv2 <= '0; ld_pair <= 1'b0; ld_q <= '0;
            for (int g = 0; g < NG; g++) ld_base[g] <= '0;
        end else begin
            case (lst)
                L_IDLE: if (eng_start) begin
                    ld_co <= '0; ld_ci <= '0; ld_g <= '0; ld_q <= '0;
                    lst <= cfg_mode_1x1 ? L_SETUP : L_PT;
                end
                L_PT: lst <= L_SETUP;                   // 3x3: pass-table read of ld_q in flight
                L_SETUP: begin                          // new tile
                    if (mode1x1) begin
                        ld_cbhw <= 12'((ld_ci >> LG_NG) * HW);
                        for (int g = 0; g < NG; g++) ld_base[g] <= '0;
                    end else begin
                        ld_cbhw <= '0;
                        for (int g = 0; g < NG; g++) ld_base[g] <= 12'(pt_rd_b[g*9 + 3 +: 6] * HW);
                    end
                    ld_j <= '0; ld_k <= '0; ld_oy <= '0;
                    lst <= L_JOB;
                end
                L_JOB: if (slot_free && !ld_zero) begin  // start copying one row
                    int y;
                    y = int'(ld_j) - 1;
                    ld_i    <= '0;
                    ld_pair <= pair_ok;
                    if (mode1x1) begin
                        ld_addr  <= 12'(ld_cbhw + ld_k * HW + (s2 ? (ld_oy << 1) : ld_oy) * W);
                        ld_addr2 <= 12'(ld_cbhw + k2 * HW + (s2 ? (oy2 << 1) : oy2) * W);
                    end else begin
                        ld_addr  <= 12'(ld_cbhw + y * W);
                        ld_addr2 <= 12'(ld_cbhw + (y + 1) * W);
                    end
                    for (int g = 0; g < NG; g++) begin
                        ld_lv[g]  <= mode1x1 ? ((ld_ci + NG * ld_k + g) < Ci) : (ld_ci < tile_mem[ld_co >> LG_NL][8 + g*8 +: 8]);
                        ld_lv2[g] <= mode1x1 ? ((ld_ci + NG * k2   + g) < Ci) : (ld_ci < tile_mem[ld_co >> LG_NL][8 + g*8 +: 8]);
                    end
                    lst <= L_ELEM;
                end
                L_ELEM: begin
                    ld_i     <= ld_i + 1;
                    ld_addr  <= ld_addr  + ((mode1x1 && s2) ? 12'd2 : 12'd1);
                    ld_addr2 <= ld_addr2 + ((mode1x1 && s2) ? 12'd2 : 12'd1);
                end
            endcase

            if (ld_job_end) begin                       // next job(s) / next tile
                ld_g <= ld_g + (ld_two ? 16'd2 : 16'd1);
                ld_j <= ld_j + (ld_two ? 8'd2 : 8'd1);
                if (ld_two) begin                       // advance (ld_k, ld_oy) by two jobs
                    ld_k  <= (k2 == 2) ? 2'd0 : k2 + 2'd1;
                    ld_oy <= (k2 == 2) ? oy2 + 7'd1 : oy2;
                end else begin
                    ld_k  <= k2;
                    ld_oy <= oy2;
                end
                if (ld_j + (ld_two ? 8'd1 : 8'd0) == J - 1) begin
                    if (last_tile(ld_co, ld_ci)) lst <= L_IDLE;
                    else begin
                        {ld_co, ld_ci} <= next_tile(ld_co, ld_ci);
                        ld_q <= ld_q + 12'd1;
                        lst <= mode1x1 ? L_SETUP : L_PT;
                    end
                end else
                    lst <= L_JOB;
            end
        end
    end

    // IFM banks: port A = host write (idle) / loader read of the first row,
    // port B = loader read of the paired row. All lanes read the same addresses.
    wire signed [DATA_WIDTH-1:0] ifm_rd [NG], ifm_rd2 [NG];
    logic [11:0]                 host_ifm_addr;

    assign host_ifm_addr = 12'(ifm_addr(ext_amem_ch, ext_amem_y, ext_amem_x, cfg_h, cfg_w));

    genvar gi;
    generate
        for (gi = 0; gi < NG; gi++) begin : g_ifm_bank
            logic signed [DATA_WIDTH-1:0] mem [IFM_DEPTH];
            logic signed [DATA_WIDTH-1:0] rd_q, rd2_q;
            logic [11:0] addr_a;
            assign addr_a = ext_amem_wr_en ? host_ifm_addr : ld_base[gi] + ld_addr;
            always_ff @(posedge clk) begin                     // port A
                if (ext_amem_wr_en && (ext_amem_ch % NG) == gi)
                    mem[addr_a] <= ext_amem_data;
                rd_q <= mem[addr_a];
            end
            always_ff @(posedge clk)                           // port B
                rd2_q <= mem[ld_base[gi] + ld_addr2];
            assign ifm_rd[gi]  = rd_q;
            assign ifm_rd2[gi] = rd2_q;
        end
    endgenerate

    // Write stage (one cycle after issue, when the BRAM data is valid)
    logic             m_we, m_zero, m_last, m_pair;
    logic [LG_NS-1:0] m_slot, m_slot2;
    logic [XW-1:0]    m_x;
    logic [NG-1:0]    m_lv, m_lv2;
    logic [NS-1:0]    zflag;              // slot holds a padding row (reads as zero)

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_we <= 1'b0; m_zero <= 1'b0; m_last <= 1'b0; m_pair <= 1'b0;
            m_slot <= '0; m_slot2 <= '0; m_x <= '0; m_lv <= '0; m_lv2 <= '0;
            zflag <= '0; loaded <= '0;
        end else begin
            m_we   <= ld_issue;
            m_zero <= ld_zero;
            m_last <= ld_last;
            m_pair  <= ld_two;
            m_slot  <= ld_g[LG_NS-1:0];
            m_slot2 <= ld_g[LG_NS-1:0] + 1'b1;
            m_x     <= XW'(ld_i);
            m_lv    <= ld_lv;
            m_lv2   <= ld_lv2;
            if (m_we) zflag[m_slot] <= m_zero;
            if (m_we && m_pair) zflag[m_slot2] <= 1'b0;
            if (layer_start)          loaded <= '0;
            else if (m_we && m_last)  loaded <= loaded + (m_pair ? 16'd2 : 16'd1);
        end
    end

    // Circular line buffer: NG lanes x NS slots x MAXW (distributed RAM, async read)
    logic [XW-1:0]                     lb_ra;
    logic [NG*NS*DATA_WIDTH-1:0]       lb_rd;       // element (g*NS + s)

    genvar lg, ls;
    generate
        for (lg = 0; lg < NG; lg++) begin : g_lb_lane
            for (ls = 0; ls < NS; ls++) begin : g_lb_slot
                logic signed [DATA_WIDTH-1:0] m [MAXW];
                always_ff @(posedge clk)
                    if (m_we && !m_zero && m_slot == ls)
                        m[m_x] <= m_lv[lg] ? ifm_rd[lg] : '0;   // zero = missing channel
                    else if (m_we && m_pair && m_slot2 == ls)
                        m[m_x] <= m_lv2[lg] ? ifm_rd2[lg] : '0;
                assign lb_rd[(lg*NS + ls)*DATA_WIDTH +: DATA_WIDTH] = m[lb_ra];
            end
        end
    endgenerate

    // ═════════════════════════════════════════════════════════════════
    // Streamer
    // ═════════════════════════════════════════════════════════════════
    logic [15:0] row_step, gb_next;
    logic        row_ready, next_ready, row_end, tile_end;

    assign row_step   = mode1x1 ? 16'd3 : (s2 ? 16'd2 : 16'd1);
    assign gb_next    = st_gb + row_step;
    assign row_ready  = 16'(loaded - st_gb)   >= 3;   // rows st_gb .. st_gb+2 written
    assign next_ready = 16'(loaded - gb_next) >= 3;
    assign row_end    = (sst == S_STREAM) && (xp == SL - 1);
    assign tile_end   = row_end && (st_oy == Ho - 1);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sst <= S_IDLE; done <= 1'b0; cycle_count <= '0;
            st_co <= '0; st_ci <= '0; st_oy <= '0; xp <= '0; st_g0 <= '0; st_gb <= '0;
            st_orow <= '0; st_mask <= '0; st_first <= 1'b0; fcnt <= '0;
        end else begin
            if (busy) cycle_count <= cycle_count + 1;
            case (sst)
                S_IDLE: if (start) begin
                    done <= 1'b0; cycle_count <= '0;
                    st_co <= '0; st_ci <= '0; st_g0 <= '0; st_gb <= '0;
                    sst <= S_WAITW;
                end
                S_WAITW: if (fst == F_FULL) sst <= S_UPD;
                S_UPD: begin                              // cycle u: update1; first position at >= u+2
                    st_oy    <= '0;
                    st_orow  <= 12'((st_co >> LG_NL) * HoWo);
                    st_first <= (st_ci == 0);
                    for (int l = 0; l < NL; l++) st_mask[l] <= (st_co + l) < Co;
                    sst <= S_WAITROW;
                end
                S_WAITROW: if (row_ready) begin xp <= '0; sst <= S_STREAM; end
                S_STREAM: begin
                    xp <= xp + 1;
                    if (row_end) begin
                        xp      <= '0;
                        st_oy   <= st_oy + 1;
                        st_orow <= st_orow + 12'(Wo);
                        if (tile_end) begin
                            st_g0 <= st_g0 + J;
                            st_gb <= st_g0 + J;
                            if (last_tile(st_co, st_ci)) begin fcnt <= '0; sst <= S_FLUSH; end
                            else begin
                                {st_co, st_ci} <= next_tile(st_co, st_ci);
                                sst <= S_WAITW;
                            end
                        end else begin
                            st_gb <= gb_next;
                            if (!next_ready) sst <= S_WAITROW;   // else: next row back to back
                        end
                    end
                end
                S_FLUSH: begin
                    fcnt <= fcnt + 1;
                    if (fcnt == 6) sst <= S_DONE;
                end
                S_DONE: begin done <= 1'b1; sst <= S_IDLE; end
                default: sst <= S_IDLE;
            endcase
        end
    end

    // ── Stream stage S0 -> S1: registered alines, xvalid1 and output tag ──
    logic        s_valid, s_pad;
    logic [6:0]  s_ox;

    always_comb begin
        if (mode1x1) begin
            s_valid = 1'b1;
            s_pad   = 1'b0;
            s_ox    = xp;
            lb_ra   = XW'(xp);
        end else begin
            // A window starts at xp: xp <= W-1, and xp even when stride = 2
            s_valid = (xp <= W - 1) && (!s2 || !xp[0]);
            s_pad   = (xp == 0) || (xp > W);                 // left / right padding
            s_ox    = s2 ? (xp >> 1) : xp;
            lb_ra   = XW'(xp - 1);
        end
    end

    logic signed [DATA_WIDTH-1:0] aline_q [NG][3];
    logic                         xvalid1_q;
    logic [11:0]                  t_addr [4];        // [0] = S1, [1..3] = X+1 .. X+3
    logic                         t_first [4];
    logic [NL-1:0]                t_mask [4];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            xvalid1_q <= 1'b0;
            for (int g = 0; g < NG; g++)
                for (int r = 0; r < 3; r++) aline_q[g][r] <= '0;
            for (int i = 0; i < 4; i++) begin t_addr[i] <= '0; t_first[i] <= 1'b0; t_mask[i] <= '0; end
        end else begin
            xvalid1_q <= (sst == S_STREAM) && s_valid;
            for (int g = 0; g < NG; g++)
                for (int r = 0; r < 3; r++) begin
                    logic [LG_NS-1:0] sl;
                    sl = st_gb[LG_NS-1:0] + LG_NS'(r);
                    if (sst != S_STREAM || s_pad || zflag[sl])
                        aline_q[g][r] <= '0;
                    else
                        aline_q[g][r] <= lb_rd[(g*NS + sl)*DATA_WIDTH +: DATA_WIDTH];
                end
            t_addr[0]  <= st_orow + 12'(s_ox);
            t_first[0] <= st_first;
            t_mask[0]  <= st_mask;
            for (int i = 1; i < 4; i++) begin
                t_addr[i] <= t_addr[i-1]; t_first[i] <= t_first[i-1]; t_mask[i] <= t_mask[i-1];
            end
        end
    end

    // ═════════════════════════════════════════════════════════════════
    // PE core
    // ═════════════════════════════════════════════════════════════════
    logic                         pe_enable, pe_update;
    logic signed [PSUM_WIDTH-1:0] pe_results [NL];
    logic [NL-1:0]                pe_results_valid;

    logic [NG*3-1:0]                core_pidx;
    logic [NL*NG*3-1:0]             core_keep;
    logic [NL*NG*3*DATA_WIDTH-1:0]  core_w;
    logic [NG*3*DATA_WIDTH-1:0]     core_ifm;
    logic [NL*PSUM_WIDTH-1:0]       core_res;
    always_comb begin
        for (int l = 0; l < NL; l++) begin
            for (int g = 0; g < NG; g++) begin
                for (int k = 0; k < 3; k++) begin
                    core_keep[(l*NG + g)*3 + k] = kstage[l][g][k];
                    core_w[((l*NG + g)*3 + k)*DATA_WIDTH +: DATA_WIDTH] = wstage[l][g][k];
                end
            end
            pe_results[l] = core_res[l*PSUM_WIDTH +: PSUM_WIDTH];
        end
        for (int g = 0; g < NG; g++) begin
            core_pidx[g*3 +: 3] = cstage[g];
            for (int r = 0; r < 3; r++)
                core_ifm[(g*3 + r)*DATA_WIDTH +: DATA_WIDTH] = aline_q[g][r];
        end
    end

    assign pe_enable = busy;
    assign pe_update = (sst == S_UPD);

    systolic_array #(
        .NL(NL), .NG(NG), .DATA_WIDTH(DATA_WIDTH), .PSUM_WIDTH(PSUM_WIDTH)
    ) pe_core (
        .clk           (clk),
        .rst_n         (rst_n),
        .enable        (pe_enable),
        .clear         (1'b0),
        .update_weight (pe_update),
        .xvalid1       (xvalid1_q),
        .mode_1x1      (mode1x1),
        .pattern_idx   (core_pidx),
        .wkeep         (core_keep),
        .weights       (core_w),
        .ifm_rows      (core_ifm),
        .results       (core_res),
        .results_valid (pe_results_valid)
    );

    // ═════════════════════════════════════════════════════════════════
    // Output accumulation (global adder): read at X+2, write at X+3
    // ═════════════════════════════════════════════════════════════════
    logic [2:0] vpipe;                 // xvalid1_q delayed 1, 2, 3 cycles
    logic       v_rd, v_wr;

    assign v_rd = vpipe[1];
    assign v_wr = vpipe[2];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) vpipe <= '0;
        else        vpipe <= {vpipe[1:0], xvalid1_q};
    end

    // Host read registers
    logic [LG_NL-1:0] host_bank_q;
    logic [11:0]      host_ofm_addr;
    wire  signed [PSUM_WIDTH-1:0] ofm_rd [NL];

    assign host_ofm_addr = 12'(ofm_addr(ext_omem_ch, ext_omem_y, ext_omem_x, cfg_ho, cfg_wo));

    genvar li;
    generate
        for (li = 0; li < NL; li++) begin : g_ofm_bank
            logic signed [PSUM_WIDTH-1:0] mem [OUT_DEPTH];
            logic signed [PSUM_WIDTH-1:0] rd_q;
            logic [11:0] ra;
            logic        we;
            always_comb begin
                we = v_wr && t_mask[3][li];
                ra = busy ? t_addr[2] : host_ofm_addr;
            end
            always_ff @(posedge clk) begin
                rd_q <= mem[ra];
                if (we) mem[t_addr[3]] <= (t_first[3] ? '0 : rd_q) + pe_results[li];
            end
            assign ofm_rd[li] = rd_q;
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (ext_omem_rd_en) host_bank_q <= ext_omem_ch[LG_NL-1:0];
        ext_omem_data <= ofm_rd[host_bank_q];
    end

endmodule
