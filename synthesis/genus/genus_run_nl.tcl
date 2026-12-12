# Copy of genus_run.tcl for the scalability runs (11 Dec 2026): NL is a setting (env NL, default 8) and the
# report names end in _nl<NL>. Everything else is unchanged.
# Cadence Genus synthesis (gpdk045 / gsclib045): HSA baseline against the novelty designs. Plan Phase R7.
#
# Runs inside the kit folder (built by make_kit.py), started by run_genus.sh, one design x one top per run:
#     DESIGN=n6 TOP=systolic_array genus -files genus_run.tcl -log logs/<name>
#
#   DESIGN   baseline | n6 | novelty            baseline = HSA (P0/P1), n6 = N1 + N6, novelty = N1 + N6 + N7
#   TOP      systolic_array | hsa_top           PE core only | whole accelerator, memories shrunk (logic only)
#   PERIOD   clock period in ns                 default 5.0 (200 MHz, as in Vivado)
#   LIBS     .lib file in lib/                  default slow_vdd1v0_basicCells.lib (0.9 V, 125 C)
#   CPUS     CPUs for this run                  default 4
#
# Reports: reports/<design>_<top>_<corner>_<period>ns/

proc env_or {name default} { if {[info exists ::env($name)]} { return $::env($name) } { return $default } }

set HERE   [pwd]
set DESIGN [env_or DESIGN ""]
set TOP    [env_or TOP systolic_array]
set PERIOD [env_or PERIOD 5.0]
set LIB    [env_or LIBS slow_vdd1v0_basicCells.lib]
set CPUS   [env_or CPUS 4]
set CORNER [lindex [split $LIB _] 0]
# HIER=1 keeps the module hierarchy (no automatic ungrouping), so identical modules (pe, pe_group) are
# synthesized the same way in every design and the Line Switches get their own area lines. Without it,
# Genus flattens each design differently and the identical MAC logic comes out in different structures.
set HIER   [env_or HIER 0]

if {[lsearch -exact {baseline n6 novelty} $DESIGN] < 0} { puts "ERROR: DESIGN must be baseline, n6 or novelty"; exit 1 }
if {[lsearch -exact {systolic_array hsa_top} $TOP] < 0} { puts "ERROR: TOP must be systolic_array or hsa_top"; exit 1 }

set RTL_DIR "$HERE/rtl/$DESIGN"
set FILES {pe.sv line_switch.sv pe_group.sv pe_line.sv systolic_array.sv}
set NL     [env_or NL 8]
set PARAMS [list [list NL $NL] {NG 4}]
if {$TOP eq "hsa_top"} {
    lappend FILES hsa_top.sv
    # Memories shrunk to a few words: in an ASIC they would be SRAM macros. Same sizes in every design.
    lappend PARAMS {IFM_DEPTH 64} {OUT_DEPTH 64} {W_DEPTH 256} {P_DEPTH 64}
    if {$DESIGN eq "n6"}      { lappend PARAMS {C_DEPTH 64} }
    if {$DESIGN eq "novelty"} { lappend PARAMS {MAXT 4} {MAXCPL 8} {Q_DEPTH 64}; lappend FILES xpm_memory_tdpram_genus.sv }
}

set NAME "${DESIGN}_${TOP}_${CORNER}_${PERIOD}ns"
if {$HIER} { append NAME "_hier" }
append NAME "_nl$NL"
set OUT  "$HERE/reports/$NAME"
file mkdir $OUT
puts "== START $NAME: params $PARAMS, period $PERIOD ns, lib $LIB, $CPUS CPUs"

set_db max_cpus_per_server   $CPUS
if {$HIER} { set_db auto_ungroup none }
set_db init_lib_search_path  "$HERE/lib"
set_db init_hdl_search_path  $RTL_DIR
read_libs $LIB

read_hdl -sv $FILES
elaborate -parameters $PARAMS $TOP
check_design -unresolved > $OUT/unresolved.rpt
check_design             > $OUT/check_design.rpt

# 200 MHz clock on port clk; inputs arrive and outputs leave 20% of a period from the clock edge
set IO [expr {0.2 * $PERIOD}]
create_clock -name clk -period $PERIOD [get_ports clk]
set_input_delay  -clock clk $IO [all_inputs]
set_output_delay -clock clk $IO [all_outputs]

set_db syn_generic_effort medium
set_db syn_map_effort     medium
set_db syn_opt_effort     medium
syn_generic
syn_map
syn_opt

report_area   > $OUT/area.rpt
report_gates  > $OUT/gates.rpt
report_timing > $OUT/timing.rpt
report_qor    > $OUT/qor.rpt
report_power  > $OUT/power.rpt
# per-instance area (PE groups, Line Switches, pass-table RAM): the option name differs between versions
if {[catch {report_area -depth 4 > $OUT/area_hier.rpt}]} { catch {report_area -detail > $OUT/area_hier.rpt} }
catch {report_power -by_hierarchy -levels 3 > $OUT/power_hier.rpt}
write_hdl > $OUT/netlist.v
write_sdc > $OUT/constraints.sdc

puts "DONE $NAME"
exit
