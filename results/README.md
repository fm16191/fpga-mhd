# Results

Raw outputs of the runs used in the paper: Orszag-Tang vortex, $500^3$ cells per FPGA, 10,000 iterations.

| Directory | Runs |
|---|---|
| `stratix10/` | Weak scaling on 1, 2, 4, 8, 16 and 32 Stratix 10 FPGAs (Noctua 2), run with `scripts/run_weak_scaling_cubic_per_device_500.sh`. Files `ws_500np<N>_x<X>_y<Y>_z<Z>`: N FPGAs, global grid X×Y×Z |
| `agilex7f_ii1/` | One Agilex 7 FPGA, II = 1, 150 MHz |
| `agilex7f_ii2/` | One Agilex 7 FPGA, II = 2, 394 MHz |

The Agilex 7 runs used `mpirun -np 1 ./mh3d.fpga -a 3 -n -t 10 -i 10000 -j 1 -k 2 -l 2 -x 500 -y 500 -z 500`.

## `.res`: program output

Standard output and standard error of `mh3d.fpga`, in this order:

1. Configuration and device information. Each FPGA holds 4 subdomains, whose arrays together fill the whole device memory (`-a 3`).
2. One line per iteration: simulated time, time step, iteration time and its breakdown.
3. Mass, total energy and momentum at the end of the run. `Change` is the absolute difference from the initial value, divided by the number of cells.
4. Timing statistics per phase (mean ± σ, min … max), estimated II, and summary.

The summary gives two throughputs:
- `(FPGA compute)`: kernel time only. Single-FPGA throughput, Table 5 of the paper.
- `(all code)`: full iteration time, including PCIe transfers and MPI exchanges. Weak-scaling throughput: 8170 MC/s on 32 FPGAs, 82.3% of 32 × 310.1 MC/s.

## `.energy`: power telemetry

Board power, sampled about once per second, including idle samples before and after the run.

- **Stratix 10**, from `bittware_power` on every node of the job: `<time s> <node> <card> Input Power <W> Watts`, for every card of the run.
- **Agilex 7**, from `bw_card_monitor`: `<time s> C1 Input Power <W> Watts` and `<time s> C1 FPGA Power <W> Watts`. The paper uses `Input Power` (total board power).
