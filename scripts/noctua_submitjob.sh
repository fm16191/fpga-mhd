#!/bin/bash

if [ -z "$1" ]; then
    echo "Usage: $0 <project_folder> [hpc|max] [seed]"
    exit 1
fi

PROJECT_DIR=$(readlink -f "$1")
MAX_TIME="24:00:00"
SEED="${3:-17}"

if [ ! -d "$PROJECT_DIR" ]; then
    echo "Error: Directory '$PROJECT_DIR' does not exist."
    exit 1
fi

SLURM_FILE="$PROJECT_DIR/fpga_compile.slurm"
LOG_FILE="hw_res"

case "${2:-hpc}" in
    hpc) FPGA_TARGET="20.4.0_hpc" ;;
    max) FPGA_TARGET="20.4.0_max" ;;
    *)
        echo "Error: Invalid target '$2'. Must be 'hpc' or 'max'."
        exit 1
        ;;
esac


cat <<EOT > "$SLURM_FILE"
#!/bin/bash
#SBATCH --job-name=fpga_$(basename "$PROJECT_DIR")
#SBATCH --output=$LOG_FILE
#SBATCH --error=$LOG_FILE
#SBATCH --time=$MAX_TIME
#SBATCH --cpus-per-task=8
#SBATCH --partition=normal
#SBATCH -q fpgasynthesis
#SBATCH --mem=96G
#SBATCH --chdir=$PROJECT_DIR

# ENV
export LC_ALL=en_US.UTF-8; export LANG=en_US.UTF-8
module reset
ml fpga devel compiler intel/oneapi/24.1.0 intel/oneapi_queue_extensions CMake/3.29.3-GCCcore-13.3.0 GCC/13.3.0
ml bittware/520n/$FPGA_TARGET || { echo "hpc or max mode hasn't been set"; exit; }

echo "Compiling for $FPGA_TARGET FPGA target, seed $SEED"

echo "START \$(date)"

# Execution with Exit Code Capture
# Note: We pipe to tee to keep output in hw_res AND capture it for the log check
echo "Compiling with BOARD_NAME=\$AOCL_BOARD_PACKAGE_ROOT:\$FPGA_BOARD_NAME"
make BOARD_NAME=\$AOCL_BOARD_PACKAGE_ROOT:\$FPGA_BOARD_NAME SEED=$SEED -Bij fpga
EXIT_CODE=\$?

echo "END \$(date)"
EOT

echo "Submitting $(basename "$PROJECT_DIR") job ..."
sbatch $SLURM_FILE

