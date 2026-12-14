#!/bin/bash
# Finals supervision (2026-12-14). Usage: tools/finals/status.sh ARRAY_ID PARAMS [ARRAY_ID PARAMS ...]
# One line per row that needs attention + a summary per array:
#   FAILED/TIMEOUT/OOM/NODE_FAIL rows (requeue candidates), RUNNING rows whose
#   metrics.jsonl is stale (>60 min), COMPLETED rows short of their step target.
WD=/work/DoyaU/vasilache/work
while [ $# -ge 2 ]; do
  AID=$1; P=$2; shift 2
  declare -A ST=()
  while IFS='|' read -r jid state; do
    idx=${jid##*_}; [[ $idx =~ ^[0-9]+$ ]] && ST[$idx]=$state
  done < <(sacct -j "$AID" -n -P -X --format=JobID,State 2>/dev/null)
  # pending ranges show as e.g. 4870000_[5-149%4]
  pend=$(squeue -h -j "$AID" -t PD -r -o %K 2>/dev/null | wc -l)
  mapfile -t ROWS < "$P"
  n_done=0; n_run=0; n_bad=0; n_pend=0
  for i in "${!ROWS[@]}"; do
    read -r cfg task seed tag rest <<< "${ROWS[$i]}"
    s=${ST[$i]:-PENDING}; s=${s%% *}
    d=$(ls -d $WD/${tag}_${task}_*_s${seed}_j${AID}_${i} 2>/dev/null | head -1)
    [ -z "$d" ] && d=$(ls -d /bucket/DoyaU/vasilache/bucket/results/dreamerv3/${tag}_${task}_*_s${seed}_j${AID}_${i} 2>/dev/null | head -1)
    step=""; age=""
    if [ -n "$d" ] && [ -f "$d/logdir/metrics.jsonl" ]; then
      step=$(tail -c 20000 "$d/logdir/metrics.jsonl" | grep -o '"step": *[0-9.e+]*' | tail -1 | grep -o '[0-9.e+]*$')
      age=$(( ($(date +%s) - $(stat -c %Y "$d/logdir/metrics.jsonl")) / 60 ))
    fi
    target=4000000; [[ $rest == *dir_atari* ]] && target=50000000
    case $s in
      COMPLETED)
        n_done=$((n_done+1))
        if [ -n "$step" ] && python3 -c "import sys; sys.exit(0 if float('$step') < 0.98*$target else 1)"; then
          echo "SHORT  $AID row $i $tag $task s$seed step=$step (COMPLETED below target)"; fi ;;
      RUNNING)
        n_run=$((n_run+1))
        [ -n "$age" ] && [ "$age" -gt 60 ] && echo "STALE  $AID row $i $tag $task s$seed step=$step metrics ${age}min old" ;;
      PENDING|REQUEUED) n_pend=$((n_pend+1)) ;;
      *) n_bad=$((n_bad+1)); echo "BAD    $AID row $i $tag $task s$seed state=$s step=$step dir=${d:-none}" ;;
    esac
  done
  echo "SUMMARY $AID ($P): ${#ROWS[@]} rows | done $n_done | running $n_run | pending $n_pend | bad $n_bad"
  unset ST
done
