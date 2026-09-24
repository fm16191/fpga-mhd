#ifndef KERNEL_H_
#define KERNEL_H_

#include <sycl/sycl.hpp>
#if FPGA_HARDWARE || FPGA_EMULATOR || FPGA_SIMULATOR
#include <sycl/ext/intel/fpga_extensions.hpp>
#define FPGA_REGISTER [[intel::fpga_register]]
#define FPGA_IVDEP    [[intel::ivdep]]
#else
#define FPGA_REGISTER
#define FPGA_IVDEP
#endif

// #pragma clang diagnostic ignored "-Weverything"
// #include <sycl/ext/intel/ac_types/ac_int.hpp>
// #pragma clang diagnostic pop

#ifdef USE_FLOAT

#define DATATYPE float
#define MPI_DATATYPE MPI_FLOAT
#define ZERO 0.0f
#define HALF 0.5f
#define ONE 1.0f
#define TWO 2.0f
#define FOUR 4.0f
#define SQRT sqrtf
#define LITERAL(X) X##f
#define MMIN std::min
#define MMAX std::max
#define ABS std::abs

#else

#define DATATYPE double
#define MPI_DATATYPE MPI_DOUBLE
#define ZERO 0.0
#define HALF 0.5
#define ONE 1.0
#define TWO 2.0
#define FOUR 4.0
#define SQRT sqrt
#define LITERAL(X) X
#define MMIN std::min
#define MMAX std::max
#define ABS std::abs

#endif

// #define NB_AC_TYPE ac_int<34, false>
// #define idx_AC_TYPE ac_int<34, false>
// #define idx_bc_AC_TYPE ac_int<3, false>

#define NB_AC_TYPE size_t
#define idx_AC_TYPE size_t
#define idx_bc_AC_TYPE size_t

constexpr size_t NBVAR{8};
// Capacities of the cascaded cyclic buffers of the kernel (powers of two, so the
// cyclic index is a bitmask instead of a modulo). Each capacity must strictly exceed
// the spatial delay it covers, measured on the local subdomain including ghost cells:
// CACHE_SIZE_Z (C_y = 2^11): delta_y = z_stride             (cache_A_*, temp_z_*)
// CACHE_SIZE   (C_x = 2^16): delta_x = y_stride * z_stride  (cache_B_*, temp_y_*)
constexpr size_t CACHE_SIZE_Z{1 << 11};
constexpr size_t CACHE_SIZE{1 << 16}; // 1<<16 = 65536

using StateBlock = sycl::vec<DATATYPE, NBVAR>;

#define SIZETNBVAR static_cast<size_t>(NBVAR)
#define SIZETCACHE_SIZE static_cast<size_t>(CACHE_SIZE)

#define TOTAL_CACHE_SIZE (CACHE_SIZE * NBVAR)

constexpr idx_bc_AC_TYPE ID{0};
constexpr idx_bc_AC_TYPE IP{1};
constexpr idx_bc_AC_TYPE IU{2};
constexpr idx_bc_AC_TYPE IV{3};

constexpr idx_bc_AC_TYPE IW{4};
constexpr idx_bc_AC_TYPE BX{5};
constexpr idx_bc_AC_TYPE BY{6};
constexpr idx_bc_AC_TYPE BZ{7};

#include <stddef.h>
#include <sys/time.h>

static inline double get_time_us(struct timespec start, struct timespec end) {
  return static_cast<double>(end.tv_sec - start.tv_sec) * 1e6 +
         static_cast<double>(end.tv_nsec - start.tv_nsec) / 1e3;
}

extern "C" double launcher(
    const DATATYPE *__restrict__ d_rhoE, const DATATYPE *__restrict__ d_uv,
    const DATATYPE *__restrict__ d_wBx, const DATATYPE *__restrict__ d_ByBz,
    DATATYPE *__restrict__ d_rhoE_next, DATATYPE *__restrict__ d_uv_next,
    DATATYPE *__restrict__ d_wBx_next, DATATYPE *__restrict__ d_ByBz_next,
    DATATYPE *__restrict__ d_BC_xmin, DATATYPE *__restrict__ d_BC_xmax,
    DATATYPE *__restrict__ d_BC_ymin, DATATYPE *__restrict__ d_BC_ymax,
    DATATYPE *__restrict__ d_BC_zmin, DATATYPE *__restrict__ d_BC_zmax,
    DATATYPE *__restrict__ Dt_next, const DATATYPE C_min, const DATATYPE gamma,
    const DATATYPE gamma_minus_one, const DATATYPE divgamma, const DATATYPE K,
    const size_t NB_X, const size_t NB_Y, const size_t NB_Z,
    const DATATYPE &DtDx, const DATATYPE &DtDy, const DATATYPE &DtDz,
    sycl::queue queue);

#endif  // KERNEL_H_
