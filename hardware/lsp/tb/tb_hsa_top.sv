/*
 * Self-checking testbench for hsa_top (Phase 4).
 *
 * Loads one test case produced by software/golden/make_vectors.py, runs the
 * layer, reads back the whole OFM and compares every value with the golden
 * model (bit-exact).
 *
 * N7: 3x3 cases carry 4-bit block codes (one per B output channels and input
 * channel) and a weight image in pass order for NL = 4 (w4.hex) or 8 (w8.hex).
 * The core needs one code per tile of NL channels, so B must be a multiple of
 * NL; otherwise the case prints [SKIP] and stops.
 *
 * Select the case with a plusarg (default: vectors/n0_tiny_3x3):
 *   Icarus : vvp sim.vvp +VEC=tb/vectors/r0_conv1
 *   Vivado : Simulation Settings > xsim.simulate.xsim.more_options =
 *            -testplusarg VEC=<absolute path>/tb/vectors/r0_conv1
 */

`timescale 1ns / 1ps

module tb_hsa_top #(
    parameter int NL = 4,       // PE lines  (paper ZCU102 config: 8) — override with -P / -generic_top
    parameter int NG = 4        // PE groups (paper ZCU102 config: 4)
);

    localparam int CLK_PERIOD = 10;

    // ── DUT signals ─────────────────────────────────────────────────
    logic        clk = 0, rst_n = 0, start = 0;
    logic        done, busy;
    logic        cfg_mode_1x1 = 0, cfg_stride2 = 0;
    logic [7:0]  cfg_c_out = 0, cfg_c_in = 0;
    logic [5:0]  cfg_h = 0, cfg_w = 0;
    logic        ext_wmem_wr_en = 0; logic [13:0] ext_wmem_addr = 0; logic signed [7:0] ext_wmem_data = 0;
    logic        ext_pmem_wr_en = 0; logic [11:0] ext_pmem_addr = 0; logic ext_pmem_data = 0;
    logic        ext_cmem_wr_en = 0; logic [7:0] ext_cmem_tile = 0, ext_cmem_ch = 0; logic [3:0] ext_cmem_data = 0;
    logic        ext_amem_wr_en = 0; logic [7:0] ext_amem_ch = 0;
    logic [5:0]  ext_amem_y = 0, ext_amem_x = 0; logic signed [7:0] ext_amem_data = 0;
    logic        ext_omem_rd_en = 0; logic [7:0] ext_omem_ch = 0;
    logic [5:0]  ext_omem_y = 0, ext_omem_x = 0;
    logic signed [31:0] ext_omem_data;
    logic [3:0]  dbg_state;
    logic [31:0] dbg_cycle_count;

    hsa_top #(.NL(NL), .NG(NG)) dut (.*);

    always #(CLK_PERIOD/2) clk = ~clk;

    // ── Test vectors ────────────────────────────────────────────────
    string       vec;
    logic [15:0] cfg_v [0:10];
    logic [7:0]  ifm_v [0:65535];
    logic [7:0]  w_v   [0:16383];
    logic [3:0]  p_v   [0:4095];
    logic [3:0]  c_v   [0:4095];
    logic [31:0] exp_v [0:65535];

    int mode, s2, Co, Ci, H, W, Ho, Wo, n_w, B, n_tiles;
    int errors, checked, fd;
    // File names are built in variables first: xsim garbles a concatenation
    // written directly inside $readmemh
    string f_cfg, f_ifm, f_w, f_p, f_c, f_exp;

    initial begin
        if (!$value$plusargs("VEC=%s", vec)) vec = "tb/vectors/n0_tiny_3x3";
        f_cfg = {vec, "/cfg.hex"}; f_ifm = {vec, "/ifm.hex"}; f_w = {vec, (NL == 8) ? "/w8.hex" : "/w4.hex"};
        f_p   = {vec, "/p.hex"};   f_c   = {vec, "/c.hex"};   f_exp = {vec, "/exp.hex"};

        fd = $fopen(f_cfg, "r");
        if (fd == 0) begin
            $display("[FAIL] Cannot open %s", f_cfg);
            $display("       Check the VEC path: absolute, forward slashes, no spaces, no trailing /");
            $finish;
        end
        $fclose(fd);

        $readmemh(f_cfg, cfg_v);
        mode = cfg_v[0]; s2 = cfg_v[1]; Co = cfg_v[2]; Ci = cfg_v[3];
        H = cfg_v[4]; W = cfg_v[5]; Ho = cfg_v[6]; Wo = cfg_v[7]; B = cfg_v[8];
        if (NL != 4 && NL != 8) begin $display("[FAIL] vectors exist for NL = 4 and 8 only"); $finish; end
        n_w = (NL == 8) ? cfg_v[10] : cfg_v[9];
        n_tiles = (Co + NL - 1) / NL;
        if (!mode && (B % NL) != 0) begin
            $display("[SKIP] block size B=%0d is not a multiple of NL=%0d: these codes cannot share a Line Switch", B, NL);
            $finish;
        end
        $readmemh(f_ifm, ifm_v, 0, Ci * H * W - 1);
        $readmemh(f_w,   w_v,   0, n_w - 1);
        $readmemh(f_p,   p_v,   0, Co * Ci - 1);
        if (!mode) $readmemh(f_c, c_v, 0, ((Co + B - 1) / B) * Ci - 1);
        $readmemh(f_exp, exp_v, 0, Co * Ho * Wo - 1);

        $display("==============================================================");
        $display(" HSA top-level test: %s", vec);
        $display(" %s  stride %0d  Co=%0d Ci=%0d  IFM %0dx%0d -> OFM %0dx%0d  (NL=%0d NG=%0d)",
                 mode ? "1x1" : "3x3", s2 ? 2 : 1, Co, Ci, H, W, Ho, Wo, NL, NG);
        $display("==============================================================");

        repeat (3) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        // Configuration first: the host IFM/OFM address decode uses H and W
        cfg_mode_1x1 = mode; cfg_stride2 = s2;
        cfg_c_out = Co; cfg_c_in = Ci; cfg_h = H; cfg_w = W;

        // ── Load memories through the host ports ───────────────────
        for (int i = 0; i < n_w; i++) begin
            @(negedge clk); ext_wmem_wr_en = 1; ext_wmem_addr = i; ext_wmem_data = w_v[i];
        end
        for (int i = 0; i < Co * Ci; i++) begin
            @(negedge clk); ext_wmem_wr_en = 0;
            ext_pmem_wr_en = 1; ext_pmem_addr = i; ext_pmem_data = p_v[i][0];
        end
        // Code memory: tile t of NL channels uses the code of block (t*NL)/B
        for (int t = 0; t < n_tiles && !mode; t++)
            for (int ci = 0; ci < Ci; ci++) begin
                @(negedge clk); ext_pmem_wr_en = 0;
                ext_cmem_wr_en = 1; ext_cmem_tile = t; ext_cmem_ch = ci; ext_cmem_data = c_v[(t * NL / B) * Ci + ci];
            end
        for (int c = 0; c < Ci; c++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) begin
                    @(negedge clk); ext_pmem_wr_en = 0; ext_cmem_wr_en = 0;
                    ext_amem_wr_en = 1; ext_amem_ch = c; ext_amem_y = y; ext_amem_x = x;
                    ext_amem_data = ifm_v[(c * H + y) * W + x];
                end
        @(negedge clk); ext_amem_wr_en = 0; ext_pmem_wr_en = 0;

        // ── Run ────────────────────────────────────────────────────
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        fork
            begin wait (done); end
            begin repeat (5_000_000) @(posedge clk); $display("[FAIL] TIMEOUT (state %0d)", dbg_state); $finish; end
        join_any
        disable fork;
        $display(" Computation finished in %0d cycles", dbg_cycle_count);

        // ── Read back and compare ──────────────────────────────────
        errors = 0; checked = 0;
        for (int co = 0; co < Co; co++)
            for (int oy = 0; oy < Ho; oy++)
                for (int ox = 0; ox < Wo; ox++) begin
                    @(negedge clk); ext_omem_rd_en = 1; ext_omem_ch = co; ext_omem_y = oy; ext_omem_x = ox;
                    @(negedge clk); ext_omem_rd_en = 0;
                    @(negedge clk);
                    checked++;
                    if (ext_omem_data !== $signed(exp_v[(co * Ho + oy) * Wo + ox])) begin
                        errors++;
                        if (errors <= 10)
                            $display("  [MISMATCH] co=%0d oy=%0d ox=%0d  got %0d  expected %0d",
                                     co, oy, ox, ext_omem_data, $signed(exp_v[(co * Ho + oy) * Wo + ox]));
                    end
                end

        $display("--------------------------------------------------------------");
        $display(" Checked %0d outputs, %0d mismatches, %0d cycles", checked, errors, dbg_cycle_count);
        if (errors == 0) $display(" TEST PASSED: RTL == golden model (bit-exact)");
        else             $display(" TEST FAILED");
        $display("==============================================================");
        $finish;
    end

endmodule
