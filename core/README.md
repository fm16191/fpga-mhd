# core

Files shared by the three variants. Build instructions are in the [main README](../README.md#build).

| File | Content |
|---|---|
| `main.cxx` | Host program: options, MPI domain decomposition, Orszag-Tang initial conditions, iteration loop, boundary exchanges, timing, end-of-run checks (conservation with Kahan summation, positivity, div(B)) |
| `kernel.hpp` | Precision (FP64 by default, FP32 with `make USE_FLOAT=1`), on-chip buffer sizes, `launcher()` declaration. The buffer sizes limit a subdomain to (ny + 2)(nz + 2) < 65536 and nz + 2 < 2048, hence `-k 2 -l 2` for 500³ cells on one FPGA |
| `queue_extensions.hpp` | One SYCL queue per MPI rank on nodes with several FPGAs, from [PC2](https://github.com/pc2/FPGA-Infrastructure-Fixes/tree/main/oneapi_queue_extensions) |
| `timers.h` | Timers (`clock_gettime`) and statistics |
| `Makefile` | Build targets (`cpu`, `fpga_emu`, `fpga_simu`, `report`, `fpga`, `recompile_fpga`) |

The kernel (`kernel.cxx`) is not here: symlink one from [`../variants/`](../variants/).
