# Kernel variants

The three `kernel.cxx` files are identical except for the attributes of the main loop (line 228) and of the two kernel launches (lines 779 and 794):

| Variant | Main loop | Kernel launch | Seed | Clock reached |
|---|---|---|---|---|
| `stratix10` | `[[intel::ivdep]]` | none | 17 | 335 MHz |
| `agilex7f_ii1` | `[[intel::ivdep]]` | `[[intel::scheduler_target_fmax_mhz(70)]]` | 11 | 150 MHz |
| `agilex7f_ii2` | `[[intel::ivdep]] [[intel::initiation_interval(2)]]` | `[[intel::scheduler_target_fmax_mhz(230)]]` | 3 | 394 MHz |

## `[[intel::ivdep]]`

The read and write indices of the cyclic on-chip buffers depend on runtime strides, so the compiler must assume they can alias and schedules the loop with a higher II. `ivdep` tells it that the loop has no loop-carried memory dependencies, which allows an II of 1. This is safe because each buffer is larger than the spatial delay it covers (paper Section 3.3, sizes in [`core/kernel.hpp`](../core/kernel.hpp)).

## Stratix 10

The 4 DDR4 banks provide 76.8 GB/s. At 335 MHz and II = 1 the kernel uses 39.7 GB/s (310 MC/s × 128 B), so it is not memory-bound. It is limited by the fabric (63% ALUTs, 50% RAM blocks, 22% DSPs): a second pipeline would not fit.

## Agilex 7

Compiled for II = 1 with no clock target, the kernel reaches 680 MHz and would need about 87 GB/s, twice the 42.7 GB/s of the 2 DDR4 banks. Above 25–26 GB/s of traffic, the board halts (memory controller deadlock) instead of stalling. The same kernel runs without problems on the Stratix 10 BSP, so we attribute this to the IA-840f BSP. The two variants keep the traffic below that limit:

- **`agilex7f_ii1` lowers the clock.** `scheduler_target_fmax_mhz(N)` is a target for the scheduler, not a cap: the clock reached is often well above it, and oneAPI has no option to cap the kernel clock. Requesting 70 MHz (seed 11) gave 150 MHz: 147 MC/s and 18.8 GB/s.
- **`agilex7f_ii2` lowers the request rate** with II = 2, giving the memory controller a free cycle between requests. Requesting 230 MHz (seed 3) gave 394 MHz: 193 MC/s and 24.7 GB/s, 31% faster than `agilex7f_ii1`.
