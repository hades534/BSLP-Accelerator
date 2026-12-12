/*
 * Testbench for Processing Element (PE)
 *
 * Verifies:
 *   1. Weight loading
 *   2. MAC computation (weight × activation + psum)
 *   3. xvalid gating (paper Fig. 7a)
 *   4. Clear/reset behavior
 *   5. Pass-through paths (activation, xvalid)
 */

`timescale 1ns / 1ps

module tb_pe;

    // ── Parameters ──────────────────────────────────────────────────
    parameter DATA_WIDTH = 8;
    parameter PSUM_WIDTH = 32;
    parameter CLK_PERIOD = 10;  // 100 MHz
    
    // ── Signals ─────────────────────────────────────────────────────
    logic                        clk;
    logic                        rst_n;
    logic                        load_weight;
    logic                        enable;
    logic                        clear;
    logic                        xvalid;
    logic signed [DATA_WIDTH-1:0] weight_in;
    logic signed [DATA_WIDTH-1:0] act_in;
    logic signed [PSUM_WIDTH-1:0] psum_in;
    logic signed [DATA_WIDTH-1:0] act_out;
    logic signed [PSUM_WIDTH-1:0] psum_out;
    logic                         xvalid_out;

    // ── DUT Instantiation ───────────────────────────────────────────
    pe #(
        .DATA_WIDTH(DATA_WIDTH),
        .PSUM_WIDTH(PSUM_WIDTH)
    ) dut (
        .clk         (clk),
        .rst_n       (rst_n),
        .load_weight (load_weight),
        .enable      (enable),
        .clear       (clear),
        .xvalid      (xvalid),
        .wkeep       (1'b1),
        .weight_in   (weight_in),
        .act_in      (act_in),
        .psum_in     (psum_in),
        .act_out     (act_out),
        .psum_out    (psum_out),
        .xvalid_out  (xvalid_out)
    );

    // ── Clock Generation ────────────────────────────────────────────
    initial clk = 0;
    always #(CLK_PERIOD/2) clk = ~clk;
    
    // ── Test Variables ──────────────────────────────────────────────
    int test_num = 0;
    int pass_count = 0;
    int fail_count = 0;
    
    // ── Helper Tasks ────────────────────────────────────────────────
    task automatic check_psum(input signed [PSUM_WIDTH-1:0] expected, input string msg);
        test_num++;
        if (psum_out === expected) begin
            pass_count++;
            $display("[PASS] Test %0d: %s (got %0d)", test_num, msg, psum_out);
        end else begin
            fail_count++;
            $display("[FAIL] Test %0d: %s (expected %0d, got %0d)", 
                     test_num, msg, expected, psum_out);
        end
    endtask
    
    task automatic check_act_out(input signed [DATA_WIDTH-1:0] expected, input string msg);
        test_num++;
        if (act_out === expected) begin
            pass_count++;
            $display("[PASS] Test %0d: %s (got %0d)", test_num, msg, act_out);
        end else begin
            fail_count++;
            $display("[FAIL] Test %0d: %s (expected %0d, got %0d)",
                     test_num, msg, expected, act_out);
        end
    endtask

    // ── Main Test Sequence ──────────────────────────────────────────
    initial begin
        $display("========================================");
        $display("  PE Testbench (with xvalid gating)");
        $display("========================================");
        
        // Initialize
        rst_n       = 0;
        load_weight = 0;
        enable      = 0;
        clear       = 0;
        xvalid      = 1;  // Valid by default
        weight_in   = 0;
        act_in      = 0;
        psum_in     = 0;
        
        // Reset
        #(CLK_PERIOD * 3);
        rst_n = 1;
        #(CLK_PERIOD);
        
        // ── Test 1: Load Weight ─────────────────────────────────────
        $display("\n--- Test: Weight Loading ---");
        weight_in   = 8'sd5;  // Weight = 5
        load_weight = 1;
        #(CLK_PERIOD);
        load_weight = 0;
        #(CLK_PERIOD);
        
        // ── Test 2: Simple MAC (xvalid=1) ───────────────────────────
        $display("\n--- Test: Simple MAC (5 x 3 + 0 = 15, xvalid=1) ---");
        act_in  = 8'sd3;   // Activation = 3
        psum_in = 32'sd0;  // Partial sum in = 0
        xvalid  = 1;
        enable  = 1;
        clear   = 1;
        #(CLK_PERIOD);
        enable = 0;
        clear  = 0;
        #(CLK_PERIOD);
        
        check_psum(32'sd15, "5 x 3 + 0 = 15 (xvalid=1)");
        check_act_out(8'sd3, "Activation pass-through = 3");
        
        // ── Test 3: MAC with Partial Sum ────────────────────────────
        $display("\n--- Test: MAC with psum (5 x 4 + 10 = 30) ---");
        act_in  = 8'sd4;
        psum_in = 32'sd10;
        xvalid  = 1;
        enable  = 1;
        #(CLK_PERIOD);
        enable = 0;
        #(CLK_PERIOD);
        
        check_psum(32'sd30, "5 x 4 + 10 = 30");
        
        // ── Test 4: xvalid gating (xvalid=0 → multiply should be 0) ──
        $display("\n--- Test: xvalid=0 gating (should skip multiply) ---");
        act_in  = 8'sd10;
        psum_in = 32'sd7;
        xvalid  = 0;       // INVALID — AND gate forces multiply to 0
        enable  = 1;
        clear   = 1;
        #(CLK_PERIOD);
        enable = 0;
        clear  = 0;
        #(CLK_PERIOD);
        
        // With xvalid=0: gated multiply = 0, so psum_out = 0 + psum_in = 7
        check_psum(32'sd7, "xvalid=0: 0 + 7 = 7 (multiply gated)");
        
        // ── Test 5: xvalid_out delay check ──────────────────────────
        $display("\n--- Test: xvalid_out delay chain ---");
        xvalid = 1;
        #(CLK_PERIOD);
        test_num++;
        if (xvalid_out === 1'b1) begin
            pass_count++;
            $display("[PASS] Test %0d: xvalid_out follows xvalid after 1 cycle", test_num);
        end else begin
            fail_count++;
            $display("[FAIL] Test %0d: xvalid_out expected 1, got %0d", test_num, xvalid_out);
        end
        
        // ── Test 6: Negative Values ─────────────────────────────────
        $display("\n--- Test: Negative values (-3 x 7 + 0 = -21) ---");
        weight_in   = -8'sd3;
        load_weight = 1;
        #(CLK_PERIOD);
        load_weight = 0;
        
        act_in  = 8'sd7;
        psum_in = 32'sd0;
        xvalid  = 1;
        enable  = 1;
        clear   = 1;
        #(CLK_PERIOD);
        enable = 0;
        clear  = 0;
        #(CLK_PERIOD);
        
        check_psum(-32'sd21, "-3 x 7 + 0 = -21");
        
        // ── Test 7: Clear accumulator ───────────────────────────────
        $display("\n--- Test: Clear accumulator ---");
        clear = 1;
        #(CLK_PERIOD);
        clear = 0;
        #(CLK_PERIOD);
        
        check_psum(32'sd0, "Accumulator cleared to 0");
        
        // ── Summary ─────────────────────────────────────────────────
        $display("\n========================================");
        $display("  PE Testbench Results");
        $display("  Passed: %0d / %0d", pass_count, test_num);
        $display("  Failed: %0d / %0d", fail_count, test_num);
        $display("========================================\n");
        
        if (fail_count == 0)
            $display("ALL TESTS PASSED!");
        else
            $display("SOME TESTS FAILED!");
        
        $finish;
    end

    // ── Waveform Dump ───────────────────────────────────────────────
    initial begin
        $dumpfile("tb_pe.vcd");
        $dumpvars(0, tb_pe);
    end

endmodule
