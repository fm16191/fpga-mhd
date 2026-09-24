#!/bin/bash

# Settings below can be overridden from the environment, e.g. TARGET=myhost ./run_folders.sh ...
# SSH host with the FPGA
TARGET="${TARGET:-mandelbrot-fpga-1}"
BASE_DIR="${BASE_DIR:-$(dirname "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")")}"
exit
# oneAPI environment script on $TARGET
ONEAPI_SETVARS="${ONEAPI_SETVARS:-/opt/intel/oneapi/setvars.sh}"
ENERGY_SCRIPT="$BASE_DIR/scripts/energy_record.sh"
DMA_ERR_STR="FPGA DMA status"
SIM_CRASH_STR="FATAL: Negative or zero timestep"

EXEC_NAME="mh3d.fpga"
STAGNATION_TIMEOUT=90

FILE_NAME="res_1fpga_10k_500x3.res"
RUN_CMD="mpirun -np 1 ./$EXEC_NAME -a 3 -n -t 10 -i 10000 -j 1 -k 2 -l 2 -x 500 -y 500 -z 500"

# FILE_NAME="res_1fpga_100_500x3.res"
# RUN_CMD="mpirun -np 1 ./$EXEC_NAME -a 3 -n -t 10 -i 100 -j 1 -k 2 -l 2 -x 500 -y 500 -z 500"

AUTO_CONFIRM=false

while getopts "y" opt; do
    case ${opt} in
        y ) AUTO_CONFIRM=true ;;
        * ) echo "Usage: $0 [-y] <build_folder>..." >&2; exit 1 ;;
    esac
done
shift $((OPTIND - 1))

# Build folders (each containing mh3d.fpga), relative to BASE_DIR
FOLDERS=("$@")
[[ ${#FOLDERS[@]} -eq 0 ]] && { echo "Usage: $0 [-y] <build_folder>..." >&2; exit 1; }

# Pre-execution Verification
echo "TARGET: $TARGET"
echo "BASE_DIR: $BASE_DIR"
echo "COMMAND: $RUN_CMD"
echo "FILE_NAME: $FILE_NAME"
echo "TARGET FOLDERS:"
printf "  - %s\n" "${FOLDERS[@]}"
echo "--------------------------------------------------"

if [[ "$AUTO_CONFIRM" == false ]]; then
    read -r -p "Confirm configuration and proceed? [y/N] " response
    if [[ ! "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
        echo "Execution aborted. User rejection."
        exit 1
    fi
else
    echo "Auto-confirmation enabled (-y). Proceeding..."
fi

for folder in "${FOLDERS[@]}"; do
    echo "Executing in $folder..."

    # Pre-execution validation: Check executable existence
    if ! ssh "$TARGET" "[ -f \"$BASE_DIR/$folder/$EXEC_NAME\" ]"; then
        echo "Bypass: Executable $EXEC_NAME does not exist in $folder."
        continue
    fi

    # Pre-execution validation: Check remote file existence
    if ssh "$TARGET" "[ -f \"$BASE_DIR/$folder/$FILE_NAME\" ]"; then
        echo "Bypass: $FILE_NAME detected in $folder."
        continue
    fi

    NRG_FILE="${FILE_NAME%.*}.energy"

    # 1. Asynchronous Launch with Power Recording Subshell
    ssh -f -n "$TARGET" "cd $BASE_DIR/$folder && nohup bash -c '
        source $ONEAPI_SETVARS --force
        sleep 1
        mpirun -np 1 ./$EXEC_NAME -a 3 -n -t 10 -i 10 -x 250 -y 250 -z 250 &> .sanity_check
        sleep 1
        $ENERGY_SCRIPT live \"$NRG_FILE\" c1 > /dev/null 2>&1 &
        ENERGY_PID=\$!
        $RUN_CMD > \"$FILE_NAME\" 2>&1
        kill \$ENERGY_PID 2>/dev/null
        killall bw_card_monitor
        wait \$ENERGY_PID 2>/dev/null
    ' > nohup_wrapper.log 2>&1 &"

    sleep 5

    # 2. Polling Monitor with Telemetry
    while true; do
        sleep 5

        STATUS=$(ssh -o ConnectTimeout=10 -o ServerAliveInterval=10 "$TARGET" "bash -s" "\"$BASE_DIR\"" "\"$folder\"" "\"$FILE_NAME\"" "\"$DMA_ERR_STR\"" "\"$EXEC_NAME\"" "\"$STAGNATION_TIMEOUT\"" "\"$SIM_CRASH_STR\"" << 'EOF'
            R_BASE_DIR="$1"
            R_FOLDER="$2"
            R_FILE="$3"
            R_DMA_STR="$4"
            R_EXEC="$5"
            R_TIMEOUT="$6"
            R_SIM_CRASH_STR="$7"
            
            TARGET_FILE="$R_BASE_DIR/$R_FOLDER/$R_FILE"
            NOW_TIME=$(date +%s)
            
            # Diagnostic: File existence
            if [ ! -f "$TARGET_FILE" ]; then
                echo "WAITING | FILE_NOT_FOUND: $TARGET_FILE"
                exit 0
            fi

            # Condition A: Hardware-level Error string
            if grep -Fq "$R_DMA_STR" "$TARGET_FILE" 2>/dev/null; then
                echo "DMA_ERROR"
                exit 0
            fi

            # Condition B: Execution Success
            if grep -iq "performance" "$TARGET_FILE" 2>/dev/null; then
                echo "SUCCESS"
                exit 0
            fi

            # Condition C: Simulation Crash
            if grep -Fq "$R_SIM_CRASH_STR" "$TARGET_FILE" 2>/dev/null; then
                echo "SIM_CRASH"
                exit 0
            fi

            # Condition D: Process Vitality (Clean Crash Detection)
            if ! pgrep -f "$R_EXEC" > /dev/null && ! pgrep -f "mpirun" > /dev/null; then 
                echo "FAILED_CRASH"
                exit 0
            fi

            # Condition E: I/O Stagnation (Deadlock / Hung MPI teardown)
            FILE_MTIME=$(stat -c %Y "$TARGET_FILE" 2>/dev/null)
            
            if [ -z "$FILE_MTIME" ]; then
                echo "ERROR | STAT_FAILED: $TARGET_FILE"
                exit 0
            fi

            FILE_AGE=$(( NOW_TIME - FILE_MTIME ))
            
            if [ "$FILE_AGE" -ge "$R_TIMEOUT" ]; then
                echo "DEADLOCK"
            else
                echo "RUNNING | AGE:${FILE_AGE}s | NOW:${NOW_TIME} | MTIME:${FILE_MTIME} | PATH:${TARGET_FILE}"
            fi
EOF
        )

        echo "status : $STATUS"

        # State Routing Logic
        if [[ "$STATUS" == "SUCCESS" ]]; then
            echo "Run completed successfully in $folder."
            break

        elif [[ "$STATUS" == "SIM_CRASH" ]]; then
            echo "Simulation collapsed in $folder. Proceeding."
            break

        elif [[ "$STATUS" == "FAILED_CRASH" ]]; then
            echo "Run crashed cleanly in $folder. No deadlock detected. Proceeding."
            break

        elif [[ "$STATUS" == "DEADLOCK" || "$STATUS" == "DMA_ERROR" ]]; then
            echo "Critical state [$STATUS] detected. Initiating hard recovery."
            
            ssh "$TARGET" "pkill -9 -f mpirun; pkill -9 -f $EXEC_NAME; pkill -9 -f energy_record.sh" 2>/dev/null

            echo "REBOOTING $TARGET - Executing $folder - $RUN_CMD ... $(ssh "$TARGET" cat $BASE_DIR/$folder/$FILE_NAME)"

            sleep 10
            
            ssh "$TARGET" "sudo reboot" 2>/dev/null

            until ssh -o ConnectTimeout=5 -o ConnectionAttempts=1 -o StrictHostKeyChecking=no "$TARGET" "exit" 2>/dev/null; do
                sleep 10
            done

            sleep 5

            ssh "$TARGET" "sudo ~/fpga_full_reconfig.sh"
            break
        fi
    done
done