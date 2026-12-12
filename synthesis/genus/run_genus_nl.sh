#!/bin/bash
# Copy of run_genus.sh for the scalability runs: NL=8 by default, reports end in _nl8. "all" = HSA and N1 + N6.
# Run one or more Genus syntheses from the kit folder.
#
#   ./run_genus.sh baseline:systolic_array n6:systolic_array     # design:top pairs
#   ./run_genus.sh all                                           # the five standard runs
#   PERIOD=2.0 ./run_genus.sh n6:systolic_array                   # another clock period (ns)
#   LIBS=fast_vdd1v0_basicCells.lib ./run_genus.sh all            # fast corner
#   CPUS=8 ./run_genus.sh novelty:hsa_top                         # CPUs per run (default 4)
#   HIER=1 ./run_genus.sh all                                     # keep the hierarchy (reports end in _hier)
#
# Logs: logs/<name>.log    Reports: reports/<name>/    name = <design>_<top>_<corner>_<period>ns

cd "$(dirname "$0")" || exit 1
export PERIOD=${PERIOD:-5.0}
export LIBS=${LIBS:-slow_vdd1v0_basicCells.lib}
export CPUS=${CPUS:-4}
export NL=${NL:-8}
corner=${LIBS%%_*}

ALL="baseline:systolic_array n6:systolic_array baseline:hsa_top n6:hsa_top"
[ "$1" = "all" ] && set -- $ALL
[ $# -eq 0 ] && { echo "usage: $0 design:top ... | all"; exit 1; }
command -v genus > /dev/null || { echo "genus not found: run 'csh' then 'source ~/Documents/cshrc_new'"; exit 1; }
[ -f "lib/$LIBS" ] || { echo "lib/$LIBS not found"; exit 1; }

mkdir -p logs reports
for run in "$@"; do
    d=${run%%:*}; t=${run##*:}
    name=${d}_${t}_${corner}_${PERIOD}ns
    [ "${HIER:-0}" = "1" ] && name=${name}_hier
    name=${name}_nl${NL}
    echo "== $name  started $(date '+%H:%M:%S')"
    DESIGN=$d TOP=$t genus -files genus_run_nl.tcl -log "logs/$name" < /dev/null > "logs/$name.stdout" 2>&1
    log=$(ls -t logs/"$name"*.log 2> /dev/null | head -1)
    [ -n "$log" ] || log="logs/$name.stdout"
    grep -E "Info=[0-9]+, Warn=[0-9]+, Error=[0-9]+, Fatal=[0-9]+" "$log" | tail -1
    if grep -q "^DONE $name" "$log" "logs/$name.stdout" 2> /dev/null; then
        echo "DONE $name  $(date '+%H:%M:%S')"
        grep -m1 -i "slack" "reports/$name/timing.rpt"
    else
        echo "FAILED $name: see $log (last lines below)"
        grep -iE "^Error|ERROR" "$log" | head -5
        tail -5 "$log"
    fi
done
