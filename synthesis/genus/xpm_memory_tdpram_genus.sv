/*
 * Synthesizable stand-in for Xilinx's xpm_memory_tdpram, for Cadence Genus (no Xilinx XPM library there).
 * Vivado uses its own XPM and must NOT read this file.
 *
 * Differences from hardware/sim/xpm_memory_tdpram_model.sv (the Icarus model), both needed by Genus:
 *   - untyped parameters (no `parameter string`);
 *   - the memory is written from ONE process only (port A). hsa_top ties port B's write enable to 0, so
 *     this is the same behaviour, and Genus does not see two drivers on the array.
 * Common clock, read latency 1, read-first on both ports, as hsa_top uses it.
 */

module xpm_memory_tdpram #(
    parameter ADDR_WIDTH_A = 6,  parameter ADDR_WIDTH_B = 6,
    parameter AUTO_SLEEP_TIME = 0,
    parameter BYTE_WRITE_WIDTH_A = 32, parameter BYTE_WRITE_WIDTH_B = 32,
    parameter CASCADE_HEIGHT = 0,
    parameter CLOCKING_MODE = "common_clock",
    parameter ECC_MODE = "no_ecc",
    parameter MEMORY_INIT_FILE = "none",
    parameter MEMORY_INIT_PARAM = "0",
    parameter MEMORY_OPTIMIZATION = "true",
    parameter MEMORY_PRIMITIVE = "auto",
    parameter MEMORY_SIZE = 2048,
    parameter MESSAGE_CONTROL = 0,
    parameter READ_DATA_WIDTH_A = 32, parameter READ_DATA_WIDTH_B = 32,
    parameter READ_LATENCY_A = 1, parameter READ_LATENCY_B = 1,
    parameter READ_RESET_VALUE_A = "0", parameter READ_RESET_VALUE_B = "0",
    parameter RST_MODE_A = "SYNC", parameter RST_MODE_B = "SYNC",
    parameter SIM_ASSERT_CHK = 0,
    parameter USE_EMBEDDED_CONSTRAINT = 0,
    parameter USE_MEM_INIT = 0,
    parameter WAKEUP_TIME = 0,
    parameter WRITE_DATA_WIDTH_A = 32, parameter WRITE_DATA_WIDTH_B = 32,
    parameter WRITE_MODE_A = "read_first", parameter WRITE_MODE_B = "read_first",
    parameter WRITE_PROTECT = 1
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
    localparam DEPTH = MEMORY_SIZE / WRITE_DATA_WIDTH_A;
    logic [WRITE_DATA_WIDTH_A-1:0] mem [DEPTH];

    assign sbiterra = 1'b0; assign dbiterra = 1'b0;
    assign sbiterrb = 1'b0; assign dbiterrb = 1'b0;

    always_ff @(posedge clka)                   // port A: read first, then write
        if (ena) begin
            douta <= mem[addra];
            if (wea[0]) mem[addra] <= dina;
        end

    always_ff @(posedge clkb)                   // port B: read only (hsa_top never writes it)
        if (enb) doutb <= mem[addrb];
endmodule
