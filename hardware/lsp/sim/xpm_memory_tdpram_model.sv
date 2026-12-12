/*
 * Behavioural stand-in for Xilinx's xpm_memory_tdpram, for simulators and tools without the Xilinx XPM
 * library (Icarus, Genus). Vivado uses its own XPM and must NOT read this file.
 *
 * Only what hsa_top uses is modelled: common clock, no byte writes, no ECC, read latency 1,
 * "read_first" write mode on both ports. Extra XPM parameters and ports are accepted and ignored.
 */

`timescale 1ns / 1ps

module xpm_memory_tdpram #(
    parameter int    ADDR_WIDTH_A = 6,  parameter int ADDR_WIDTH_B = 6,
    parameter int    AUTO_SLEEP_TIME = 0,
    parameter int    BYTE_WRITE_WIDTH_A = 32, parameter int BYTE_WRITE_WIDTH_B = 32,
    parameter int    CASCADE_HEIGHT = 0,
    parameter string CLOCKING_MODE = "common_clock",
    parameter string ECC_MODE = "no_ecc",
    parameter string MEMORY_INIT_FILE = "none",
    parameter string MEMORY_INIT_PARAM = "0",
    parameter string MEMORY_OPTIMIZATION = "true",
    parameter string MEMORY_PRIMITIVE = "auto",
    parameter int    MEMORY_SIZE = 2048,
    parameter int    MESSAGE_CONTROL = 0,
    parameter int    READ_DATA_WIDTH_A = 32, parameter int READ_DATA_WIDTH_B = 32,
    parameter int    READ_LATENCY_A = 1, parameter int READ_LATENCY_B = 1,
    parameter string READ_RESET_VALUE_A = "0", parameter string READ_RESET_VALUE_B = "0",
    parameter string RST_MODE_A = "SYNC", parameter string RST_MODE_B = "SYNC",
    parameter int    SIM_ASSERT_CHK = 0,
    parameter int    USE_EMBEDDED_CONSTRAINT = 0,
    parameter int    USE_MEM_INIT = 0,
    parameter int    WAKEUP_TIME = 0,
    parameter int    WRITE_DATA_WIDTH_A = 32, parameter int WRITE_DATA_WIDTH_B = 32,
    parameter string WRITE_MODE_A = "read_first", parameter string WRITE_MODE_B = "read_first",
    parameter int    WRITE_PROTECT = 1
)(
    input  logic                          sleep,
    input  logic                          clka, rsta, ena, regcea,
    input  logic [WRITE_DATA_WIDTH_A/BYTE_WRITE_WIDTH_A-1:0] wea,
    input  logic [ADDR_WIDTH_A-1:0]       addra,
    input  logic [WRITE_DATA_WIDTH_A-1:0] dina,
    input  logic                          injectsbiterra, injectdbiterra,
    output logic [READ_DATA_WIDTH_A-1:0]  douta,
    output logic                          sbiterra, dbiterra,
    input  logic                          clkb, rstb, enb, regceb,
    input  logic [WRITE_DATA_WIDTH_B/BYTE_WRITE_WIDTH_B-1:0] web,
    input  logic [ADDR_WIDTH_B-1:0]       addrb,
    input  logic [WRITE_DATA_WIDTH_B-1:0] dinb,
    input  logic                          injectsbiterrb, injectdbiterrb,
    output logic [READ_DATA_WIDTH_B-1:0]  doutb,
    output logic                          sbiterrb, dbiterrb
);
    localparam int DEPTH = MEMORY_SIZE / WRITE_DATA_WIDTH_A;
    logic [WRITE_DATA_WIDTH_A-1:0] mem [DEPTH];

    assign sbiterra = 1'b0; assign dbiterra = 1'b0;
    assign sbiterrb = 1'b0; assign dbiterrb = 1'b0;

    always_ff @(posedge clka)                   // port A, read first
        if (ena) begin
            douta <= mem[addra];
            if (wea[0]) mem[addra] <= dina;
        end

    always_ff @(posedge clkb)                   // port B, read first
        if (enb) begin
            doutb <= mem[addrb];
            if (web[0]) mem[addrb] <= dinb;
        end
endmodule
