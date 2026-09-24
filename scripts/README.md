# Scripts

The scripts used for the paper, as run on our machines. They contain site-specific settings (host names, modules, Slurm options) and must be adapted before use.

- **`noctua_submitjob.sh <build_folder> [hpc|max] [seed]`** writes and submits a Slurm job that runs `make fpga SEED=<seed>` (default 17) on Noctua 2, using the `bittware/520n/20.4.0_<hpc|max>` BSP. The compilation log is written to `<build_folder>/hw_res`.
- **`noctua_compileSEED.sh <build_folder> <seed>...`** makes one copy of `<build_folder>` per seed (`<build_folder>_hpc_SEED_<seed>`) and submits each with `noctua_submitjob.sh`. `<build_folder>` is a flat copy of `core/` with the variant's `kernel.cxx`. Run it from the folder that contains `noctua_submitjob.sh`.
- **`run_weak_scaling_cubic_per_device_500.sh [N...]`**, run from a build folder, submits one Slurm job per FPGA count N (default 1 2 4 8 16 32), with 4 subdomains of 500 × 250 × 250 cells per FPGA. Each job does a short warm-up run, then records power with `energy_record.sh` on every node during the measured run. The folder name must contain `hpc` or `max` to select the BSP.
- **`energy_record.sh live <output_file> [c0|c1|all]`** records board power about once per second into `<output_file>` until stopped (`start` runs it in the background, `stop` ends it). It uses `bw_card_monitor` on the Agilex 7 host and `bittware_power` on Noctua 2 nodes, chosen by host name. The `.energy` files in `results/` were produced by this script.

## Analysis

The scripts in `analysis/` compute the paper's numbers from `results/`. They need Python 3 with `numpy`, `pandas` and `plotly` (`kaleido` for PDF export; `matplotlib` for `plot_hydro3d.py`), and write their outputs to the current folder.

| Command | Output |
|---|---|
| `python3 analysis/stratix10_weak_scaling.py ../results/stratix10` | Time breakdown per FPGA count, weak-scaling figure (`.html`, `.pdf`) and LaTeX macros (`fpga_latex_metrics.tex`): throughput, power, efficiency |
| `python3 analysis/agilex7_metrics.py ../results/agilex7f_ii2/<run>.res` | Clock, throughput, memory traffic, mean and peak power of an Agilex 7 run (`agilex_metrics.tex`). Works on `agilex7f_ii1` too |
| `python3 analysis/power_stats.py <run>.energy [-t <W>]` | Power statistics per card, over the samples above `<W>` watts (default 85 for the Stratix 10; about 62 for the Agilex 7) |
| `python3 analysis/aocl_read.py <build_folder>` | Resources and clock of a compiled design, from the Quartus report embedded in its `.aocx` or `mh3d.fpga` (read with `aocl binedit` if available, otherwise directly from the file). `results/stratix10/aocl.report` is that report for the `stratix10` build |
| `python3 analysis/plot_hydro3d.py <prefix>_*.csv [-v rho] [-a z]` | One image per CSV output file of `mh3d.fpga`, in `frames/`: a slice through the middle of the domain |
