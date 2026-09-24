#!/bin/bash

# ==============================================================================
# CONFIGURATION & ENVIRONMENT DETECTION
# ==============================================================================
ITERATIONS=10000
LOCAL_DIM_X=500
LOCAL_DIM_Y=250
LOCAL_DIM_Z=250
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")

if [[ "$(hostname)" == *"mandelbrot-fpga"* ]]; then
    MODE="LOCAL"
    DEFAULT_SCALING=(1 2)
else
    MODE="SLURM"
    DEFAULT_SCALING=(1 2 4 8 16 32)

    case "$(basename $PWD)" in
      *hpc*) fpga_target="20.4.0_hpc" ;;
      *max*) fpga_target="20.4.0_max" ;;
      *)     echo "Error: 'hpc' or 'max' not found in path." >&2; exit 1 ;;
    esac
    export fpga_target
    echo "Targeting a $fpga_target device"
fi

SCALING_FACTORS=("${DEFAULT_SCALING[@]}")
[ "$#" -gt 0 ] && SCALING_FACTORS=("$@")

# ==============================================================================
# MAIN ROUTING LOOP
# ==============================================================================

echo "EXECUTION MODE: $MODE"

for NP in "${SCALING_FACTORS[@]}"; do

    # Enforce hardware constraints for LOCAL execution
    if [ "$MODE" = "LOCAL" ] && [ "$NP" -gt 2 ]; then
        echo "SKIP: NP=$NP exceeds LOCAL maximum of 2."
        continue
    fi

    # Power of 2 validation via short-circuit evaluation
    (( NP > 0 && !(NP & (NP - 1)) )) || { echo "SKIP: NP=$NP is not a valid power of 2."; continue; }

    # Topology Solver
    # Base initialization for NP=1 implements the 4-subdomain virtualization constraint (1x2x2)
    J=1; K=2; L=2
    TMP_NP=$NP
    AXIS=0 # 0=X, 1=Y, 2=Z

    while (( TMP_NP > 1 )); do
        (( AXIS == 0 )) && (( J <<= 1 ))
        (( AXIS == 1 )) && (( K <<= 1 ))
        (( AXIS == 2 )) && (( L <<= 1 ))

        (( AXIS = (AXIS + 1) % 3 ))
        (( TMP_NP >>= 1 ))
    done

    # Calculate global domain dimensions based on fixed local maximums
    X=$(( J * LOCAL_DIM_X ))
    Y=$(( K * LOCAL_DIM_Y ))
    Z=$(( L * LOCAL_DIM_Z ))

    # Define Filenames
    JOB_NAME="ws_500np${NP}"
    RES_FILE="${JOB_NAME}_x${X}_y${Y}_z${Z}.res"
    NRG_FILE="${JOB_NAME}_x${X}_y${Y}_z${Z}.energy"

    if grep -qsi "performance" "$RES_FILE"; then
        echo "SKIP: Valid $RES_FILE present."
        continue
    fi

    echo "PROCESS: NP=$NP | Topo: $J x $K x $L | Global: $X x $Y x $Z"

    # ==========================================================================
    # SLURM EXECUTION BRANCH
    # ==========================================================================
    if [ "$MODE" = "SLURM" ]; then
        NODES=$(( (NP + 1) / 2 ))
        SLURM_FILE="${JOB_NAME}.slurm"

        cat <<EOT > "$SLURM_FILE"
#!/bin/bash
#SBATCH --job-name=$JOB_NAME
#SBATCH --output=${JOB_NAME}.out
#SBATCH --error=${JOB_NAME}.err
#SBATCH --time=02:00:00
#SBATCH --partition=fpga
#SBATCH --nodes=$NODES
#SBATCH --ntasks=$NP
#SBATCH -A "hpc-prf-mhdfpga"
#SBATCH --constraint=bittware_520n_${fpga_target}
#SBATCH --exclusive


module reset; module load fpga devel compiler GCC/13.3.0 CMake/3.29.3-GCCcore-13.3.0; module load intel/oneapi/24.1.0 intel/oneapi_queue_extensions bittware/520n/${fpga_target}

echo "START: \$(date)"
echo "CONFIG: NP=$NP (-j $J -k $K -l $L) Global X=$X Y=$Y Z=$Z"

# Warmup
mpirun -np $NP ./mh3d.fpga -a 3 -n -t 10 -j $J -k $K -l $L -i 3 -x $X -y $Y -z $Z

# 1. Start Energy Recording (Foreground via 'live')
if [ -f "$SCRIPT_DIR/energy_record.sh" ]; then
    srun --nodes=$NODES --ntasks=$NODES --ntasks-per-node=1 bash -c '
        TARGET="all"
        if [ "\$SLURM_NODEID" -eq $(( NODES - 1 )) ] && [ $(( NP % 2 )) -ne 0 ]; then
            TARGET="c1"
        fi
        "$SCRIPT_DIR/energy_record.sh" live "$NRG_FILE" "\$TARGET"
    ' > /dev/null 2>&1 &
    
    SRUN_ENERGY_PID=\$!
    sleep 2
fi

# 2. Run Application
mpirun -np $NP ./mh3d.fpga -a 3 -n -t 10 -j $J -k $K -l $L -i $ITERATIONS -x $X -y $Y -z $Z > "$RES_FILE" 2>&1

EXIT_CODE=\$?

# 3. Distributed Energy Stop
if [ -n "\$SRUN_ENERGY_PID" ]; then
    kill \$SRUN_ENERGY_PID 2>/dev/null
    wait \$SRUN_ENERGY_PID 2>/dev/null
fi
EOT
        sbatch "$SLURM_FILE"
        echo "SUBMITTED: Slurm Job $JOB_NAME"

    # ==========================================================================
    # LOCAL EXECUTION BRANCH
    # ==========================================================================
    else
 
        if [ -f "$SCRIPT_DIR/energy_record.sh" ]; then
            TARGET="all"
            [ "$NP" -eq 1 ] && TARGET="c1"
            "$SCRIPT_DIR/energy_record.sh" live "$NRG_FILE" "$TARGET" > /dev/null 2>&1 &
            ENERGY_PID=$!
            sleep 2
        fi

        mpirun -np $NP ./mh3d.fpga -a 3 -n -t 10 -j $J -k $K -l $L -i $ITERATIONS -x $X -y $Y -z $Z > "$RES_FILE" 2>&1

        if [ -n "$ENERGY_PID" ]; then
            kill $ENERGY_PID 2>/dev/null
            wait $ENERGY_PID 2>/dev/null
        fi
        echo "COMPLETED: Local Run $JOB_NAME"
    fi

done