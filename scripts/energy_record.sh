#!/bin/bash

monitor_mandelbrot() {
  local out="$1"
  local target="$2"
  local cards=()

  [[ "$target" =~ ^(c0|all)$ ]] && cards+=(0)
  [[ "$target" =~ ^(c1|all)$ ]] && cards+=(1)

  for i in "${cards[@]}"; do
    bw_card_monitor -p 1 -c "$i" -s human -m 'Total Input Power|Total FPGA Power' --output_fmt '{time:.2f} {name:30s} {presentReading: 9.3f} {units: <9s}' \
    | sed --unbuffered -e "s/Total/C$i/" >> "$out" &
  done
  wait
}

monitor_n2fpga() {
  local out="$1"
  local target="$2"
  local start_time
  start_time=$(date +%s.%N)

  while :; do
    local curr_time
    curr_time=$(date +%s.%N)
    local elapsed
    elapsed=$(awk -v t1="$curr_time" -v t0="$start_time" 'BEGIN {printf "%.2f", t1-t0}')
    
    bittware_power | awk -v t="$elapsed" -v tgt="$target" -v host="$(hostname)" '
    /^acl/ {
      raw_card = $1
      sub(/acl/, "c", raw_card)
      sub(/:/, "", raw_card)

      if (tgt != "all" && raw_card != tgt) next;

      card_out = raw_card
      sub(/c/, "C", card_out)

      val = $2
      sub(/W/, "", val)

      # INJECT HOSTNAME FOR CLUSTER IDENTIFICATION
      printf "%.2f %s %s Input Power %8.3f Watts\n", t, host, card_out, val
      fflush()
    }' >> "$out"
    sleep 1
  done
}

start() {
  [[ -z "$1" ]] && { echo "Error: Output file required."; exit 1; }
  local output_file="$1"
  local target="${2:-all}"
  target="${target,,}" 

  [[ ! "$target" =~ ^(c0|c1|all)$ ]] && { echo "Error: Target must be c0, c1, or all."; exit 1; }

  > "$output_file" 

  local host
  host=$(hostname)

  if [[ "$host" == *"mandelbrot-fpga"* ]]; then
    "$0" monitor_mandelbrot "$output_file" "$target" &
  elif [[ "$host" == *"n2fpga"* ]]; then
    "$0" monitor_n2fpga "$output_file" "$target" &
  else
    echo "Error: Unrecognized hostname."
    exit 1
  fi
}

live() {
  [[ -z "$1" ]] && { echo "Error: Output file required."; exit 1; }
  local output_file="$1"
  local target="${2:-all}"
  target="${target,,}" 

  [[ ! "$target" =~ ^(c0|c1|all)$ ]] && { echo "Error: Target must be c0, c1, or all."; exit 1; }

  > "$output_file" 

  local host
  host=$(hostname)

  # Execute synchronously (no trailing &)
  if [[ "$host" == *"mandelbrot-fpga"* ]]; then
    monitor_mandelbrot "$output_file" "$target"
  elif [[ "$host" == *"n2fpga"* ]]; then
    monitor_n2fpga "$output_file" "$target"
  else
    echo "Error: Unrecognized hostname."
    exit 1
  fi
}

stop() {
  pkill -f "bw_card_monitor"
  pkill -f "bittware_power"
  pkill -f "$0 monitor_"
}

case "$1" in
  start)
    start "$2" "$3"
    ;;
  stop)
    stop
    ;;
  live)
    live "$2" "$3"
    ;;
  monitor_mandelbrot)
    monitor_mandelbrot "$2" "$3"
    ;;
  monitor_n2fpga)
    monitor_n2fpga "$2" "$3"
    ;;
  *)
    echo "Usage: $0 {start|live <output_file> [c0|c1|all] | stop}"
    exit 1
    ;;
esac