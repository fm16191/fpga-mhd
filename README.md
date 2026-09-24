# Full Magnetohydrodynamics Solver on HPC FPGAs: A Novel Dataflow Approach

<!-- [![Paper: Elsevier JPDC](https://img.shields.io/badge/Paper-Elsevier%20JPDC-blue.svg)](https://www.sciencedirect.com/journal/journal-of-parallel-and-distributed-computing) `[DOI will be inserted upon acceptance]` -->
[![License: CC BY](https://img.shields.io/badge/License-CC%20BY-lightgrey.svg)](LICENSE)
[![Standard: oneAPI / SYCL](https://img.shields.io/badge/Language-SYCL%20%2F%20oneAPI-orange.svg)](https://www.intel.com/content/www/us/en/developer/tools/oneapi/overview.html)
[![Arithmetic: IEEE 754 FP64](https://img.shields.io/badge/Precision-Double%20Precision%20(FP64)-green.svg)](https://en.wikipedia.org/wiki/Double-precision_floating-point_format)
[![Targets: Stratix 10 & Agilex 7](https://img.shields.io/badge/Hardware-Stratix%2010%20%7C%20Agilex%207-purple.svg)](https://www.intel.com/content/www/us/en/products/details/fpga.html)

![3D Orszag-Tang Vortex Simulation](mhd_orszag_tang.png)

*Density of the Orszag-Tang vortex at t = 0.5, in the z mid-plane, from a run on an FPGA.*

Source code, scripts and raw measurement logs for the paper **"Full Magnetohydrodynamics Solver on HPC FPGAs: A Novel Dataflow Approach"**, submitted to the *Journal of Parallel and Distributed Computing*.

3D ideal MHD, cell-centered finite volumes in double precision (FP64), written in SYCL (Intel oneAPI) for Intel Stratix 10 and Agilex 7 FPGAs.

## Key results

- **Flux Reuse:** each cell computes 3 Riemann fluxes instead of 6, using flux anti-symmetry. The 6-flux design needed more than 120% of the logic and RAM and could not be routed; the 3-flux design uses 63% (Stratix 10) and 48% (Agilex 7) of the ALUTs.
- **Decoupled memory hierarchy:** The input state is cached in a shift register and cascaded BRAM buffers, which avoids read-port conflicts and uses about 65% fewer BRAMs.
- Stratix 10: 310 MC/s at 94.7 W, 3.27 MC/s/W (NVIDIA A100: 5.05 MC/s/W).
- Agilex 7: 193 MC/s at 69.0 W, 2.80 MC/s/W, with half the memory bandwidth of the Stratix 10 board. The board (2 DDR4 banks) deadlocks above about 25 GB/s of memory traffic. Two strategies keep the traffic below that limit, detailed in [`variants/`](variants/README.md): lowering the clock (II = 1, 150 MHz, 147 MC/s), or throttling the pipeline (II = 2), which lets the clock rise to 394 MHz.
- **Weak scaling:** 8170 MC/s on 32 Stratix 10 FPGAs, 82.3% efficiency. Efficiency is limited by PCIe and MPI transfers, which are not overlapped with computation.

## Repository layout

```text
core/       Host driver, headers and Makefile, shared by all variants
variants/   One kernel.cxx per hardware configuration (see variants/README.md)
results/    Raw run logs (.res) and power telemetry (.energy) used in the paper
scripts/    Compilation and run scripts, as used on our machines
```

The A100 GPU baseline (ARK2_MHD, Kokkos) is not included in this repository.

## Hardware variants

| Variant | FPGA (board) | DDR4 | Kernel attributes | Seed | $f$ (MHz) | MC/s | GB/s | W | MC/s/W |
|---|---|---|---|---|---|---|---|---|---|
| [`stratix10`](variants/) | Stratix 10 GX 2800 (BittWare 520N) | 4 banks, 76.8 GB/s | none | 17 | 335 | 310 | 39.7 | 94.7 | 3.27 |
| [`agilex7f_ii1`](variants/) | Agilex 7 AGF 027 (BittWare IA-840f) | 2 banks, 42.7 GB/s | `scheduler_target_fmax_mhz(70)` | 11 | 150 | 147 | 18.8 | 52.4 | 2.81 |
| [`agilex7f_ii2`](variants/) | Agilex 7 AGF 027 (BittWare IA-840f) | 2 banks, 42.7 GB/s | `initiation_interval(2)`, `scheduler_target_fmax_mhz(230)` | 3 | 394 | 193 | 24.7 | 69.0 | 2.80 |

Values from Table 5 of the paper. Throughput is measured on kernel time; memory traffic is throughput × 128 B per cell (8 FP64 values read and written).

## Build

Requirements:
- Intel oneAPI Base Toolkit with FPGA support (`icpx`), tested with 2024.1.0.
- Quartus Prime Pro and the board support package (BSP) of the target board:
  - Stratix 10: BittWare 520N BSP `20.4.0_hpc` (Quartus 20.4), board `p520_hpc_sg280l`.
  - Agilex 7: BittWare IA-840f oneAPI ASP, OFS 2023.1 (Quartus 23.1 patch 0.02iofs).
- MPI: Intel MPI 2024.1.0, or an MPI whose `mpicxx` accepts `-cxx=icpx`.

On the PC2 Noctua 2 cluster:

```bash
module reset
module load fpga devel compiler intel/oneapi/24.1.0 intel/oneapi_queue_extensions CMake/3.29.3-GCCcore-13.3.0 GCC/13.3.0
module load bittware/520n/20.4.0_hpc
```

Select a variant: the Makefile builds `core/kernel.cxx`.

```bash
cd core
ln -sf ../variants/stratix10/kernel.cxx kernel.cxx
```

Then build:

| Command | Output | Use |
|---|---|---|
| `make cpu` | `mh3d.cpu` | Host CPU build, for functional testing |
| `make fpga_emu` | `mh3d.fpga_emu` | FPGA emulator |
| `make fpga_simu` | `mh3d.fpga_simu` | Cycle-accurate simulation (not used for the paper, untested) |
| `make report BOARD_NAME=...` | `.prj/reports/report.html` | Early resource and II estimates, in minutes |
| `make fpga BOARD_NAME=... [SEED=17]` | `kernel.so`, `mh3d.fpga` | Full hardware compilation, several hours |
| `make recompile_fpga` | `mh3d.fpga` | Relink the host program against an existing `kernel.so` |

`BOARD_NAME` is `<board_package_root>:<board_variant>`, e.g. `$AOCL_BOARD_PACKAGE_ROOT:$FPGA_BOARD_NAME` on Noctua 2, or `<oneapi-asp root>/ia840f:ofs_ia840f` for the IA-840f. The default in the Makefile is a placeholder: always set it.

`SEED` is the Quartus place-and-route seed (default 17). The paper's builds used `SEED=17` (`stratix10`), `SEED=11` (`agilex7f_ii1`) and `SEED=3` (`agilex7f_ii2`):

```bash
make fpga BOARD_NAME=<board_package_root>:<board_variant> SEED=3
```

Object files and `kernel.so` are not rebuilt when switching targets or seeds: run `make clean` in between, and delete `kernel.so` (which `make clean` keeps) or use a separate build folder per seed.

## Run

`./mh3d.fpga -h` lists the options. Single-FPGA runs in the paper use a $500^3$ grid, split into 4 subdomains of $500 \times 250 \times 250$ cells so that a YZ plane fits in the on-chip cache:

```bash
mpirun -np 1 ./mh3d.fpga -a 3 -n -t 10 -i 10000 -j 1 -k 2 -l 2 -x 500 -y 500 -z 500
```

- `-x -y -z`: global grid.
- `-j -k -l`: number of subdomains along each axis.
- `-i`: number of iterations. `-t`: final simulated time. `-n`: no file output.
- `-a`: allocation strategy for the device arrays. `1` maximum: a single subdomain uses the whole device memory; `2` minimal: arrays sized to the subdomain; `3` maximum shared: the device memory is divided between the subdomains of the FPGA. Hardware builds use `3` whenever an FPGA holds more than one subdomain, as in all the paper's runs.

Weak scaling keeps $500^3$ cells per FPGA, one MPI rank per FPGA:

| FPGAs (`-np`) | `-x -y -z` | `-j -k -l` |
|---|---|---|
| 1 | 500 500 500 | 1 2 2 |
| 2 | 1000 500 500 | 2 2 2 |
| 4 | 1000 1000 500 | 2 4 2 |
| 8 | 1000 1000 1000 | 2 4 4 |
| 16 | 2000 1000 1000 | 4 4 4 |
| 32 | 2000 2000 1000 | 4 8 4 |

## Test case and validation

All runs use the 3D Orszag-Tang vortex: 2D initial conditions extruded along $z$, periodic boundaries, $\gamma = 5/3$, CFL = 0.4, 10,000 iterations, FP64.

Total mass and energy are computed on the host with Kahan summation and printed at the end of each run. As reported in the paper, the 3-flux and 6-flux schemes agree to about $10^{-16}$ on CPU. Single-FPGA runs show a mass drift of about $10^{-13}$, caused by the reordering of FP64 operations in the pipeline.

## Acknowledgments

- `core/queue_extensions.hpp` (one SYCL queue per MPI rank on multi-FPGA nodes) comes from the Paderborn Center for Parallel Computing (PC2): [FPGA-Infrastructure-Fixes/oneapi_queue_extensions](https://github.com/pc2/FPGA-Infrastructure-Fixes/tree/main/oneapi_queue_extensions), see also [oneapi_mpi_example](https://github.com/pc2/FPGA-examples/tree/main/oneapi_mpi_example).
- Stratix 10 experiments ran on the Noctua 2 cluster at PC2.

## Citation

```bibtex
@article{mordant2026mhd_fpga,
  author    = {François-Xavier Mordant and Charles Prouveur and Pascal Tremblin and Nicolas Gac},
  title     = {Full Magnetohydrodynamics Solver on HPC FPGAs: A Novel Dataflow Approach},
  journal   = {Journal of Parallel and Distributed Computing},
  year      = {2026},
  note      = {Submitted}
}
```

See also [CITATION.cff](CITATION.cff).
