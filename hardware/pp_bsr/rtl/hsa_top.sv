/*
 * HSA Top-Level: controller + buffers + PE core (paper Fig. 5, Sec. IV)
 *
 * Computes one convolution layer, bit-exact with software/golden/hsa_golden.py:
 *     OFM[co][oy][ox] = sum_ci sum_k w * IFM      (int8 x int8 -> int32 accumulation)
 *   3x3 mode : six-pattern kernels (P0-P5, N1), padding 1, stride 1 or 2. The NL kernels of one
 *              tile that read the same input channel share one pattern code (N6), so the core has
 *              one Line Switch per input lane, in front of the broadcast
 *   1x1 mode : N:M-pruned kernels, padding 0, stride 1 or 2
 * Post-processing (BN/ReLU/requantization) is not part of this module.
 *
 * Dataflow (weight-stationary). Tiles are visited in the order
 *     for co_base in 0, NL, ...:  for ci_base in 0, STEP, ...     (STEP = NG for 3x3, 3*NG for 1x1)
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
 *   3x3: group g of every line <- channel ci_base + g, slot r <- padded row oy*s + r - 1
 *   1x1: group g, PE k          <- channel ci_base + NG*k + g, row oy*s
 *
 * Memory layouts (host-visible):
 *   weights : 3x3 w[(co*Ci + ci)*3 + k] = retained weight in kernel column k
 *             1x1 w[co*Ci + ci]         = weight (0 if pruned)
 *   index   : p[co*Ci + ci] = N:M keep bit (1x1 only)
 *   codes   : c[(co/NL)*Ci + ci] = 3-bit pattern code (3x3 only), one per (tile of NL output
 *             channels, input channel), shared by the tile's NL kernels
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
    parameter C_DEPTH    = 1024      // pattern codes: (Co/NL) * Ci <= 16 * 64 for ResNet-20/56 at NL = 4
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
    input  logic [11:0]                  ext_cmem_addr,
    input  logic [2:0]                   ext_cmem_data,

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

    // Tile order helpers
    function automatic logic last_tile(input logic [7:0] co, input logic [7:0] ci);
        return ({1'b0, ci} + {1'b0, ci_step} >= {1'b0, Ci}) && ({1'b0, co} + 9'(NL) >= {1'b0, Co});
    endfunction

    function automatic logic [15:0] next_tile(input logic [7:0] co, input logic [7:0] ci);
        if ({1'b0, ci} + {1'b0, ci_step} < {1'b0, Ci}) return {co, 8'(ci + ci_step)};
        else                                          return {8'(co + NL), 8'd0};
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
            fst <= F_IDLE; wf_co <= '0; wf_ci <= '0; f_idx <= '0; f_hold <= 1'b0;
        end else begin
            case (fst)
                F_IDLE: if (layer_start) begin
                    wf_co <= '0; wf_ci <= '0; f_idx <= '0; fst <= F_RUN;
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
                            f_idx <= '0; fst <= F_RUN;
                        end
                    end
                end
            endcase
        end
    end

    // Weight / index / code memories and the weight stage
    localparam int CW = $clog2(C_DEPTH);
    logic signed [DATA_WIDTH-1:0] w_mem [W_DEPTH];
    logic                         p_mem [P_DEPTH];
    logic [2:0]                   c_mem [C_DEPTH];
    logic signed [DATA_WIDTH-1:0] w_rd;
    logic                         p_rd;
    logic [2:0]                   c_rd;
    logic [13:0]                  w_ra;
    logic [11:0]                  p_ra;
    logic [CW-1:0]                c_ra;
    logic                         f_valid, f_issue;
    logic                         f_issue_d, f_valid_d;
    logic [7:0]                   f_l_d, f_g_d, f_k_d;

    always_comb begin
        int co, ci;
        co = wf_co + f_l;
        ci = mode1x1 ? (wf_ci + NG * f_k + f_g) : (wf_ci + f_g);
        f_issue = (fst == F_RUN) && (f_idx < NW);
        f_valid = (co < Co) && (ci < Ci);
        w_ra = '0; p_ra = '0; c_ra = '0;
        if (f_valid) begin
            w_ra = mode1x1 ? 14'(co * Ci + ci) : 14'((co * Ci + ci) * 3 + f_k);
            p_ra = 12'(co * Ci + ci);
            c_ra = CW'((wf_co >> LG_NL) * Ci + ci);     // the tile's shared code for this lane
        end
    end

    always_ff @(posedge clk) begin
        if (ext_wmem_wr_en) w_mem[ext_wmem_addr] <= ext_wmem_data;
        if (ext_pmem_wr_en) p_mem[ext_pmem_addr] <= ext_pmem_data;
        if (ext_cmem_wr_en) c_mem[ext_cmem_addr[CW-1:0]] <= ext_cmem_data;
        w_rd <= w_mem[w_ra];
        p_rd <= p_mem[p_ra];
        c_rd <= c_mem[c_ra];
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
                    // line 0's read of each lane carries the tile's shared code
                    if (f_l_d == 0 && f_k_d == 0) cstage[f_g_d] <= f_valid_d ? c_rd : 3'd0;
                    kstage[f_l_d][f_g_d][f_k_d] <= f_valid_d;   // all 3 pattern weights kept
                end
            end
        end
    end

    // ═════════════════════════════════════════════════════════════════
    // Row loader: IFM banks -> circular line buffer
    // ═════════════════════════════════════════════════════════════════
    typedef enum logic [1:0] {L_IDLE, L_SETUP, L_JOB, L_ELEM} lstate_t;
    lstate_t lst;

    logic [7:0]  ld_co, ld_ci, ld_j;
    logic [1:0]  ld_k;
    logic [6:0]  ld_oy, ld_i;
    logic [15:0] ld_g;                    // global index of the job being loaded
    logic [15:0] loaded;                  // number of jobs completely written
    logic [11:0] ld_cbhw, ld_addr, ld_addr2;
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
            ld_lv <= '0; ld_lv2 <= '0; ld_pair <= 1'b0;
        end else begin
            case (lst)
                L_IDLE: if (layer_start) begin
                    ld_co <= '0; ld_ci <= '0; ld_g <= '0; lst <= L_SETUP;
                end
                L_SETUP: begin                          // new ci tile
                    ld_cbhw <= 12'((ld_ci >> LG_NG) * HW);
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
                        ld_lv[g]  <= mode1x1 ? ((ld_ci + NG * ld_k + g) < Ci) : ((ld_ci + g) < Ci);
                        ld_lv2[g] <= mode1x1 ? ((ld_ci + NG * k2   + g) < Ci) : ((ld_ci + g) < Ci);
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
                        lst <= L_SETUP;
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
            assign addr_a = ext_amem_wr_en ? host_ifm_addr : ld_addr;
            always_ff @(posedge clk) begin                     // port A
                if (ext_amem_wr_en && (ext_amem_ch % NG) == gi)
                    mem[addr_a] <= ext_amem_data;
                rd_q <= mem[addr_a];
            end
            always_ff @(posedge clk)                           // port B
                rd2_q <= mem[ld_addr2];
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
