/*
 * Self-checking testbench for the PE core (systolic_array.sv)
 *
 * Checks the timing contract documented in pe_group.sv, on a small core
 * (NL=2 lines x NG=2 groups). N1 + N6: each lane has one six-route Line Switch,
 * shared by the lines; every pattern code is exercised:
 *   3x3 mode: window x enters at cycle x (xvalid1 = 1 for x <= L-3) and
 *             line l outputs  sum_g sum_k w[l][g][k] * LS_g(rows_g)[k][x+k]  at cycle x+3
 *   1x1 mode: line l outputs  sum_g sum_k w[l][g][k] * rows_g[k][x]        at cycle x+3
 *   index gating: a PE with wkeep=0 contributes nothing
 */

`timescale 1ns / 1ps

module tb_systolic_array;

    localparam int NL = 2, NG = 2, DW = 8, PW = 32, L = 7;
    localparam int CLK_PERIOD = 10;

    logic clk = 0, rst_n = 0, enable = 0, update_weight = 0, xvalid1 = 0, mode_1x1 = 0;
    logic [NG*3-1:0]       pattern_idx = '0;
    logic [NL*NG*3-1:0]    wkeep = '1;
    logic [NL*NG*3*DW-1:0] weights = '0;
    logic [NG*3*DW-1:0]    ifm_rows = '0;
    logic [NL*PW-1:0]      results;
    logic [NL-1:0]         results_valid;

    systolic_array #(.NL(NL), .NG(NG), .DATA_WIDTH(DW), .PSUM_WIDTH(PW)) dut (
        .clk(clk), .rst_n(rst_n), .enable(enable), .clear(1'b0),
        .update_weight(update_weight), .xvalid1(xvalid1), .mode_1x1(mode_1x1),
        .pattern_idx(pattern_idx), .wkeep(wkeep), .weights(weights),
        .ifm_rows(ifm_rows), .results(results), .results_valid(results_valid));

    always #(CLK_PERIOD/2) clk = ~clk;

    int w    [NL][NG][3];
    int pat  [NG];                                  // lane pattern code, shared by the lines

    // Row read by PE_k for each pattern code (must match LS_ROUTES in hsa_golden.py)
    function automatic int route(int code, int k);
        case (code)
            1: return (k == 0) ? 2 : (k == 1) ? 1 : 0;
            2: return (k == 0) ? 0 : (k == 1) ? 2 : 1;
            3: return (k == 0) ? 1 : (k == 1) ? 0 : 2;
            4: return (k == 0) ? 1 : (k == 1) ? 2 : 0;
            5: return (k == 0) ? 2 : (k == 1) ? 0 : 1;
            default: return k;
        endcase
    endfunction
    int keep [NL][NG][3];
    int rows [NG][3][L];
    int errors = 0, checks = 0;

    function automatic int expected(int l, int x, bit m1x1);
        int s = 0;
        for (int g = 0; g < NG; g++)
            for (int k = 0; k < 3; k++) begin
                int r = m1x1 ? k : route(pat[g], k);          // lane g's Line Switch
                int e = m1x1 ? rows[g][k][x] : rows[g][r][x + k];
                if (keep[l][g][k]) s += w[l][g][k] * e;
            end
        return s;
    endfunction

    task automatic load_weights();
        for (int g = 0; g < NG; g++)
            pattern_idx[g*3 +: 3] = mode_1x1 ? 3'd0 : 3'(pat[g]);
        for (int l = 0; l < NL; l++)
            for (int g = 0; g < NG; g++) begin
                for (int k = 0; k < 3; k++) begin
                    weights[((l*NG + g)*3 + k)*DW +: DW] = w[l][g][k];
                    wkeep[(l*NG + g)*3 + k] = keep[l][g][k][0];
                end
            end
        @(negedge clk) update_weight = 1;
        @(negedge clk) update_weight = 0;
        repeat (3) @(negedge clk);
    endtask

    // Stream L elements; at cycle c the output of window c-3 is checked
    task automatic run_stream(string name, bit m1x1);
        int last = m1x1 ? L - 1 : L - 3;               // last window start
        enable = 1;
        for (int c = 0; c < L + 4; c++) begin
            @(negedge clk);
            if (c >= 3 && (c - 3) <= last)
                for (int l = 0; l < NL; l++) begin
                    int got = $signed(results[l*PW +: PW]);
                    int exp = expected(l, c - 3, m1x1);
                    checks++;
                    if (got !== exp) begin
                        errors++;
                        $display("  [FAIL] %s line %0d window %0d: got %0d expected %0d", name, l, c - 3, got, exp);
                    end
                end
            xvalid1 = (c <= last);
            for (int g = 0; g < NG; g++)
                for (int k = 0; k < 3; k++)
                    ifm_rows[(g*3 + k)*DW +: DW] = (c < L) ? rows[g][k][c] : 0;
        end
        enable = 0; xvalid1 = 0;
        $display("  %-34s done", name);
    endtask

    initial begin
        $display("==============================================================");
        $display(" PE core testbench (NL=%0d, NG=%0d, stream length %0d)", NL, NG, L);
        $display("==============================================================");
        for (int l = 0; l < NL; l++)
            for (int g = 0; g < NG; g++) begin
                for (int k = 0; k < 3; k++) begin
                    w[l][g][k] = $urandom_range(0, 30) - 15;
                    keep[l][g][k] = 1;
                end
            end
        for (int g = 0; g < NG; g++)
            for (int k = 0; k < 3; k++)
                for (int x = 0; x < L; x++) rows[g][k][x] = $urandom_range(0, 254) - 127;

        repeat (3) @(negedge clk); rst_n = 1;

        for (int c = 0; c < 6; c += 2) begin            // codes (0,1), (2,3), (4,5) on the two lanes
            pat[0] = c; pat[1] = c + 1;
            mode_1x1 = 0; load_weights();
            run_stream($sformatf("3x3 mode, lane codes %0d and %0d", c, c + 1), 0);
        end

        mode_1x1 = 1; load_weights();
        run_stream("1x1 mode (staggered PE2/PE3)", 1);

        keep[0][0][1] = 0; keep[1][1][2] = 0;              // prune two weights via the index
        load_weights();
        run_stream("1x1 mode with index gating", 1);

        $display("--------------------------------------------------------------");
        $display(" %0d checks, %0d failures", checks, errors);
        if (errors == 0) $display(" TEST PASSED");
        else             $display(" TEST FAILED");
        $display("==============================================================");
        $finish;
    end

endmodule
