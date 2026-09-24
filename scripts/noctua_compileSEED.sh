#!/bin/bash

base="$1"; shift

fpga_target=20.4.0_hpc
# fpga_target=20.4.0_max

echo "Compiling for $fpga_target, on seeds $@"

echo "continue ?"
read

[ -d "$base" ] || { echo "Error: No folder $base"; exit 1; }
[ -f "./noctua_submitjob.sh" ] || { echo "Error: noctua_submitjob.sh not found in current directory"; exit 1; }
grep -q 'Xsseed=$(SEED)' "$base/Makefile" || { echo "Error: $base/Makefile does not use the SEED variable"; exit 1; }

for f in "$@"; do
    ff="${base}_${fpga_target//20.4.0_/}_SEED_${f}"
    [ -f "$ff/hw_res" ] && { echo "$ff/hw_res already exists"; continue; }
    mkdir -p "$ff" && { echo "$ff" created; } || { echo "Fail $ff"; exit 1; }
    cp "$base"/{main.cxx,kernel.cxx,kernel.hpp,Makefile,timers.h,queue_extensions.hpp} "$ff"/ 2>/dev/null
    # sed -i "s/20.4.0_*/${fpga_target}/" "$ff/Makefile"

    ./noctua_submitjob.sh "$ff" "${fpga_target//20.4.0_/}" "$f"
done
