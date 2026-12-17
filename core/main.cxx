#include "kernel.hpp"
#include "timers.h"
// Include the provided extension for safe device allocation
#include "queue_extensions.hpp" 

#include <cctype>
#include <chrono>
#include <filesystem>
#include <getopt.h>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stddef.h>
#include <string>
#include <thread>
#include <vector>

#include <mpi.h>
#include <sycl/sycl.hpp>

using namespace sycl;
using namespace std::chrono_literals;

using std::cerr;
using std::cout;
using std::setprecision;
using std::sin;
using std::sqrt;
using std::stoi;
using std::vector;
using std::chrono::high_resolution_clock;

using std::string;
using std::stringstream;

// Defaults
static size_t NB_SUBDOMAINS_X = 1;
static size_t NB_SUBDOMAINS_Y = 1;
static size_t NB_SUBDOMAINS_Z = 1;

static size_t SUBDOMAIN_SIZE_X;
static size_t SUBDOMAIN_SIZE_Y;
static size_t SUBDOMAIN_SIZE_Z;

static size_t NB_X = 200;
static size_t NB_Y = 200;
static size_t NB_Z = 100;
static double MAX_T = 1;

static size_t MAX_IT = 1000;
static size_t write_interval = 0;
static string out_filename = "output"; // default
static bool disable_write = false;

static int ALLOC_STRAT = 1; // 1=Max, 2=Minimal, 3=Interleaved

static int rank, nprocs;
static bool single_device_mode = false;

constexpr size_t ghost_size = 1;

size_t align_bytes = 64; // Default alignment : 512 bits
size_t elems_per_align = 1;

inline size_t pad_to_align(size_t elems) {
    return ((elems + elems_per_align - 1) / elems_per_align) * elems_per_align;
}

enum class BC_side : unsigned int {
    XMIN = 0, XMAX = 1,
    YMIN = 2, YMAX = 3,
    ZMIN = 4, ZMAX = 5
};

constexpr size_t bc_side_idx(const BC_side side) { return static_cast<size_t>(side); }

constexpr size_t bc_side_length(const BC_side side, const size_t nb_x, const size_t nb_y, const size_t nb_z) {
    switch (side) {
        case BC_side::XMIN: case BC_side::XMAX: return nb_y * nb_z;
        case BC_side::YMIN: case BC_side::YMAX: return nb_x * nb_z;
        case BC_side::ZMIN: case BC_side::ZMAX: return nb_x * nb_y;
    }
    return 0;
}

class sub_domain {
    public:
    sycl::queue &queue;

    size_t nb_x, nb_y, nb_z;             // Actual domain size (without ghost cells)
    size_t x_stride, y_stride, z_stride; // Domain dimensions including ghost cells
    size_t zy_stride;                    // Combined stride for z and y dimensions
    size_t domain_size;                  // Total elements including ghost cells (x_stride * y_stride * z_stride)
    size_t max_device_elements;          // Maximum device elements for alignment (size_max)
    size_t optimal_phase_shift_elements;
    size_t buffer_size_bytes_2vars;      // Size in bytes for 2 variables data transfer
    std::array<size_t, 6> bc_lengths{};
    size_t grid_i = 0, grid_j = 0, grid_k = 0;

    vector<DATATYPE> h_rhoE, h_uv, h_wBx, h_ByBz;
    std::array<vector<DATATYPE>, 6> h_BC;
    std::array<vector<DATATYPE>, 6> h_recv_BC;

    DATATYPE *d_BC[6]{};
    DATATYPE* phase_pad = nullptr;

    // Device pointers
    DATATYPE *d_rhoE = nullptr, *d_uv = nullptr, *d_wBx = nullptr, *d_ByBz = nullptr;
    DATATYPE *d_rhoE_next = nullptr, *d_uv_next = nullptr, *d_wBx_next = nullptr, *d_ByBz_next = nullptr;
    DATATYPE *Dt_next = nullptr;

    // Dummy constructor
    sub_domain(sycl::queue &q)
        : queue(q), nb_x(0), nb_y(0), nb_z(0), x_stride(0), y_stride(0), z_stride(0), zy_stride(0), domain_size(0),
          max_device_elements(0), optimal_phase_shift_elements(0), buffer_size_bytes_2vars(0) { }

    sub_domain(sycl::queue &q, size_t nx, size_t ny, size_t nz, size_t max_elements, size_t phase_shift, size_t i, size_t j, size_t k) 
        : queue(q), nb_x(nx), nb_y(ny), nb_z(nz), max_device_elements(max_elements), optimal_phase_shift_elements(phase_shift), grid_i(i), grid_j(j), grid_k(k) {
        x_stride = nb_x + 2*ghost_size;
        y_stride = nb_y + 2*ghost_size;
        z_stride = nb_z + 2*ghost_size;
        zy_stride = z_stride * y_stride;
        domain_size = x_stride * zy_stride;
        buffer_size_bytes_2vars = 2*domain_size * sizeof(DATATYPE);
        init();
    }

    ~sub_domain() { cleanup(); }

    // Disable copy
    sub_domain(const sub_domain &) = delete;
    sub_domain &operator=(const sub_domain &) = delete;

    sub_domain(sub_domain &&other) noexcept
        : queue(other.queue), nb_x(other.nb_x), nb_y(other.nb_y), nb_z(other.nb_z), x_stride(other.x_stride),
          y_stride(other.y_stride), z_stride(other.z_stride), zy_stride(other.zy_stride),
          domain_size(other.domain_size), max_device_elements(other.max_device_elements),
          optimal_phase_shift_elements(other.optimal_phase_shift_elements),
          buffer_size_bytes_2vars(other.buffer_size_bytes_2vars), bc_lengths(other.bc_lengths),
          h_rhoE(std::move(other.h_rhoE)), h_uv(std::move(other.h_uv)), h_wBx(std::move(other.h_wBx)),
          h_ByBz(std::move(other.h_ByBz)), h_BC(std::move(other.h_BC)), h_recv_BC(std::move(other.h_recv_BC))
    {
        d_rhoE      = other.d_rhoE;
        d_uv        = other.d_uv;
        d_wBx       = other.d_wBx;
        d_ByBz      = other.d_ByBz;

        d_rhoE_next = other.d_rhoE_next;
        d_uv_next   = other.d_uv_next;
        d_wBx_next  = other.d_wBx_next;
        d_ByBz_next = other.d_ByBz_next;

        Dt_next     = other.Dt_next;

        for (size_t idx = 0; idx < 6; ++idx) {
            d_BC[idx]      = other.d_BC[idx];
            other.d_BC[idx] = nullptr;
        }

        other.d_rhoE      = nullptr;
        other.d_uv        = nullptr;
        other.d_wBx       = nullptr;
        other.d_ByBz      = nullptr;
        other.d_rhoE_next = nullptr;
        other.d_uv_next   = nullptr;
        other.d_wBx_next  = nullptr;
        other.d_ByBz_next = nullptr;
        other.Dt_next     = nullptr;
    }

    sub_domain &operator=(sub_domain &&other) noexcept = delete;

    size_t bc_elements(const BC_side side) const { return bc_lengths[bc_side_idx(side)]; }
    size_t bc_bytes(const BC_side side) const { return NBVAR * bc_elements(side) * sizeof(DATATYPE); }

    void attach_device_memory(DATATYPE *p_rhoE, DATATYPE *p_uv, DATATYPE *p_wBx, DATATYPE *p_ByBz,
                              DATATYPE *p_rhoE_n, DATATYPE *p_uv_n, DATATYPE *p_wBx_n, DATATYPE *p_ByBz_n,
                              DATATYPE *p_BC[6], DATATYPE *p_pad, DATATYPE *p_Dt_n)
    {
        d_rhoE = p_rhoE; d_uv = p_uv; d_wBx = p_wBx; d_ByBz = p_ByBz;
        d_rhoE_next = p_rhoE_n; d_uv_next = p_uv_n; d_wBx_next = p_wBx_n; d_ByBz_next = p_ByBz_n;
        for (size_t i = 0; i < 6; ++i) d_BC[i] = p_BC[i];
        phase_pad = p_pad; Dt_next = p_Dt_n;
    }

    private:
    void init() {
        h_rhoE = vector<DATATYPE>(2 * domain_size);
        h_uv   = vector<DATATYPE>(2 * domain_size);
        h_wBx  = vector<DATATYPE>(2 * domain_size);
        h_ByBz = vector<DATATYPE>(2 * domain_size);

        for (size_t idx = 0; idx < h_BC.size(); ++idx) {
            const auto side = static_cast<BC_side>(idx);
            bc_lengths[idx] = bc_side_length(side, nb_x, nb_y, nb_z);
            h_BC[idx] = vector<DATATYPE>(NBVAR * bc_lengths[idx]);
            h_recv_BC[idx] = vector<DATATYPE>(NBVAR * bc_lengths[idx]);
        }

        if (max_device_elements < domain_size) throw std::bad_alloc(); 
    }

    void cleanup() {
        if (d_rhoE)      { sycl::free(d_rhoE, queue); d_rhoE = nullptr; }
        if (d_uv)        { sycl::free(d_uv, queue); d_uv = nullptr; }
        if (d_wBx)       { sycl::free(d_wBx, queue); d_wBx = nullptr; }
        if (d_ByBz)      { sycl::free(d_ByBz, queue); d_ByBz = nullptr; }

        if (d_rhoE_next) { sycl::free(d_rhoE_next, queue); d_rhoE_next = nullptr; }
        if (d_uv_next)   { sycl::free(d_uv_next, queue); d_uv_next = nullptr; }
        if (d_wBx_next)  { sycl::free(d_wBx_next, queue); d_wBx_next = nullptr; }
        if (d_ByBz_next) { sycl::free(d_ByBz_next, queue); d_ByBz_next = nullptr; }

        if (Dt_next)     { sycl::free(Dt_next, queue); Dt_next = nullptr; }
        for (size_t idx = 0; idx < 6; ++idx) {
            if (d_BC[idx]) { sycl::free(d_BC[idx], queue); d_BC[idx] = nullptr; }
        }

        if (phase_pad) { sycl::free(phase_pad, queue); phase_pad = nullptr; }
    }
};

static int print_usage(char *exec) {
    printf("Magneto Hydrodynamics 3D\n");
    printf("Usage : %s [-jklxyztiowhna]\n\n", exec);
    printf("Options : \n"
        " -a Set allocation strategy: 1=Max(Hardware default), 2=Minimal(Emu default), 3=Interleaved. Default: %d\n"
        " -j Set the number of sub-domains in the X axis. (--sdx) Default : %ld\n"
        " -k Set the number of sub-domains in the Y axis. (--sdy) Default : %ld\n"
        " -l Set the number of sub-domains in the Z axis. (--sdz) Default : %ld\n"
        " -x Set the number of spatial grid points in the X axis. Default : %ld\n"
        " -y Set the number of spatial grid points in the Y axis. Default : %ld\n"
        " -z Set the number of spatial grid points in the Z axis. Default : %ld\n"
        " -t Set the time at which the simulation stops (does not translate to iterations count). Default : %.2e\n"
        " -i Set the max number of iterations. First of iterations or timestep is reached stops the simulation. Default : no limitation\n"
        " -o Set the output filename. Default : %s\n"
        " -w Write result data each <w> timestep. Default : only write final result\n"
        " -n Disable all file output. Data transfer to host only occurs on final iteration. Default: false\n"
        "\n"
        " -h, --help Show this message and exit\n",
        ALLOC_STRAT, NB_SUBDOMAINS_X, NB_SUBDOMAINS_Y, NB_SUBDOMAINS_Z, NB_X, NB_Y, NB_Z, MAX_T, out_filename.c_str());
    return 0;
}

static void write_results(const vector<vector<vector<sub_domain>>> &subdomains, const size_t iteration, const double timestep) {
    namespace fs = std::filesystem;
    stringstream ss;
    ss << out_filename << "_" << iteration << "_" << std::fixed << std::setprecision(4) << timestep << ".csv";
    std::string filename = ss.str();
    stringstream buffer;

    for (size_t sd_i = 0; sd_i < NB_SUBDOMAINS_X; ++sd_i) {
    for (size_t sd_j = 0; sd_j < NB_SUBDOMAINS_Y; ++sd_j) {
    for (size_t sd_k = 0; sd_k < NB_SUBDOMAINS_Z; ++sd_k) {
        size_t sd_index = sd_i * (NB_SUBDOMAINS_Y * NB_SUBDOMAINS_Z) + sd_j * NB_SUBDOMAINS_Z + sd_k;
        if (rank != sd_index % nprocs) continue;
        const sub_domain &cur = subdomains[sd_i][sd_j][sd_k];

        // get local idx
        for (size_t cur_i = 0; cur_i < cur.nb_x; ++cur_i) {
        for (size_t cur_j = 0; cur_j < cur.nb_y; ++cur_j) {
        for (size_t cur_k = 0; cur_k < cur.nb_z; ++cur_k) {
            // local idx in subdomain .. accounting for ghost cells
            const size_t local_sd_index = (cur_i + ghost_size) * cur.zy_stride + (cur_j + ghost_size) * cur.z_stride + (cur_k + ghost_size);
            // global position in the whole domain
            const size_t i = SUBDOMAIN_SIZE_X * sd_i + cur_i;
            const size_t j = SUBDOMAIN_SIZE_Y * sd_j + cur_j;
            const size_t k = SUBDOMAIN_SIZE_Z * sd_k + cur_k;

            buffer << i << ',' << j << ',' << k << ','
                << cur.h_rhoE[2*local_sd_index]   << ','
                << cur.h_rhoE[2*local_sd_index+1] << ','
                << cur.h_uv  [2*local_sd_index]   << ','
                << cur.h_uv  [2*local_sd_index+1] << ','
                << cur.h_wBx [2*local_sd_index]   << ','
                << cur.h_wBx [2*local_sd_index+1] << ','
                << cur.h_ByBz[2*local_sd_index]   << ','
                << cur.h_ByBz[2*local_sd_index+1] << '\n';
        }}}
    }}}

    // Each process write it's subdomain data into final csv file in parallel, no race conditions/interleaving
    std::string local_data = buffer.str();
    MPI_Offset local_size = local_data.size();
    MPI_Offset offset = 0;

    // Compute global byte offset for this rank using an exclusive prefix sum (Exscan)
    // Based on MPI ranks, computing the prefix sum of the local_size and rank's offset to compute next's offset.
    MPI_Exscan(&local_size, &offset, 1, MPI_OFFSET, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) offset = 0;

    const std::string header = "x,y,z,rho,E,mx,my,mz,Bx,By,Bz\n";
    const MPI_Offset header_size = header.size();
    MPI_File fh;

    if (rank == 0) { // Truncating content
        MPI_File_open(MPI_COMM_SELF, filename.c_str(), MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
        MPI_File_set_size(fh, 0);
        MPI_File_close(&fh);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    MPI_File_open(MPI_COMM_WORLD, filename.c_str(), MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);

    // Header
    if (rank == 0) MPI_File_write_at(fh, 0, header.c_str(), header.size(), MPI_CHAR, MPI_STATUS_IGNORE);

    offset += header_size;

    // Each rank writes its data at its unique offset (non-overlapping, no race condition or interleaving)
    MPI_File_write_at(fh, offset, local_data.c_str(), local_size, MPI_CHAR, MPI_STATUS_IGNORE);

    MPI_File_close(&fh);
}

static double compute_total_mass(const vector<vector<vector<sub_domain>>> &subdomains)
{
    long double total_mass = 0.0L;
    long double c = 0.0L;

    for (size_t sd_i = 0; sd_i < NB_SUBDOMAINS_X; ++sd_i) {
    for (size_t sd_j = 0; sd_j < NB_SUBDOMAINS_Y; ++sd_j) {
    for (size_t sd_k = 0; sd_k < NB_SUBDOMAINS_Z; ++sd_k) {
        size_t sd_index = sd_i * (NB_SUBDOMAINS_Y * NB_SUBDOMAINS_Z) + sd_j * NB_SUBDOMAINS_Z + sd_k;
        if (rank != sd_index % nprocs) continue;
        const sub_domain &cur = subdomains[sd_i][sd_j][sd_k];

        for (size_t cur_i = ghost_size; cur_i < cur.x_stride - ghost_size; ++cur_i) {
        for (size_t cur_j = ghost_size; cur_j < cur.y_stride - ghost_size; ++cur_j) {
        for (size_t cur_k = ghost_size; cur_k < cur.z_stride - ghost_size; ++cur_k) {
            const size_t local_sd_index = cur_i * cur.zy_stride + cur_j * cur.z_stride + cur_k;
            long double var = static_cast<long double>(cur.h_rhoE[2*local_sd_index]);
            long double t = total_mass + var;
            // Kahan summation compensation: improves numerical accuracy by tracking lost low-order bits during floating-point addition.
            if (fabsl(total_mass) >= var) c += (total_mass - t) + var;
            else c += (var - t) + total_mass;
            total_mass = t;
        }}}
    }}}

    double global_initial_mass;
    double local_initial_mass = static_cast<double>(total_mass + c);
    MPI_Allreduce(&local_initial_mass, &global_initial_mass, 1, MPI_DATATYPE, MPI_SUM, MPI_COMM_WORLD);
    return global_initial_mass;
}

static double ensure_mass_conservation(double initial_mass, const vector<vector<vector<sub_domain>>> &subdomains, const size_t it, const double t) {
    double current_mass = compute_total_mass(subdomains);
    if (rank == 0) {
        double mass_change = fabs(initial_mass - current_mass) / double(NB_X * NB_Y * NB_Z);
        printf("[it=%4lu] t=%.4e Total density : %.7e, change in mass: %.1e (should be close to 0)\n", it, t, current_mass, mass_change);
        return mass_change;
    }
    return 0.0;
}

static void compute_global_invariants(const vector<vector<vector<sub_domain>>> &subdomains, double invariants[5]) {
    long double sums[5] = {0.0L, 0.0L, 0.0L, 0.0L, 0.0L};
    long double c[5] = {0.0L, 0.0L, 0.0L, 0.0L, 0.0L};

    for (size_t sd_i = 0; sd_i < NB_SUBDOMAINS_X; ++sd_i) {
    for (size_t sd_j = 0; sd_j < NB_SUBDOMAINS_Y; ++sd_j) {
    for (size_t sd_k = 0; sd_k < NB_SUBDOMAINS_Z; ++sd_k) {
        size_t sd_index = sd_i * (NB_SUBDOMAINS_Y * NB_SUBDOMAINS_Z) + sd_j * NB_SUBDOMAINS_Z + sd_k;
        if (rank != sd_index % nprocs) continue;
        const sub_domain &cur = subdomains[sd_i][sd_j][sd_k];

        for (size_t cur_i = ghost_size; cur_i < cur.x_stride - ghost_size; ++cur_i) {
        for (size_t cur_j = ghost_size; cur_j < cur.y_stride - ghost_size; ++cur_j) {
        for (size_t cur_k = ghost_size; cur_k < cur.z_stride - ghost_size; ++cur_k) {
            const size_t idx = cur_i * cur.zy_stride + cur_j * cur.z_stride + cur_k;

            long double vars[5] = {
                static_cast<long double>(cur.h_rhoE[2*idx]),     // Mass (rho)
                static_cast<long double>(cur.h_rhoE[2*idx+1]),   // Total Energy (E)
                static_cast<long double>(cur.h_uv[2*idx]),       // Px (rho * ux)
                static_cast<long double>(cur.h_uv[2*idx+1]),     // Py (rho * uy)
                static_cast<long double>(cur.h_wBx[2*idx])       // Pz (rho * uz)
            };

            for (int v = 0; v < 5; ++v) {
                long double y = vars[v] - c[v];
                long double t = sums[v] + y;
                c[v] = (t - sums[v]) - y;
                sums[v] = t;
            }
        }}}
    }}}
    double local_sums[5];
    for (int v = 0; v < 5; ++v) local_sums[v] = static_cast<double>(sums[v]);
    MPI_Allreduce(local_sums, invariants, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

static void compute_divergence_and_positivity(const vector<vector<vector<sub_domain>>> &subdomains, double DX, double DY, double DZ, double &max_divB, double &mean_divB, int &positivity_fault) {
    long double divB_sum = 0.0L;
    long double c = 0.0L;
    double local_max_divB = 0.0;
    int local_fault = 0;

    for (size_t sd_i = 0; sd_i < NB_SUBDOMAINS_X; ++sd_i) {
    for (size_t sd_j = 0; sd_j < NB_SUBDOMAINS_Y; ++sd_j) {
    for (size_t sd_k = 0; sd_k < NB_SUBDOMAINS_Z; ++sd_k) {
        size_t sd_index = sd_i * (NB_SUBDOMAINS_Y * NB_SUBDOMAINS_Z) + sd_j * NB_SUBDOMAINS_Z + sd_k;
        if (rank != sd_index % nprocs) continue;
        const sub_domain &cur = subdomains[sd_i][sd_j][sd_k];

        for (size_t cur_i = ghost_size; cur_i < cur.x_stride - ghost_size; ++cur_i) {
        for (size_t cur_j = ghost_size; cur_j < cur.y_stride - ghost_size; ++cur_j) {
        for (size_t cur_k = ghost_size; cur_k < cur.z_stride - ghost_size; ++cur_k) {
            const size_t idx = cur_i * cur.zy_stride + cur_j * cur.z_stride + cur_k;

            if (cur.h_rhoE[2*idx] <= 0.0 || cur.h_rhoE[2*idx+1] <= 0.0) local_fault = 1;

            const size_t idx_xp = (cur_i+1) * cur.zy_stride + cur_j * cur.z_stride + cur_k;
            const size_t idx_xm = (cur_i-1) * cur.zy_stride + cur_j * cur.z_stride + cur_k;
            const size_t idx_yp = cur_i * cur.zy_stride + (cur_j+1) * cur.z_stride + cur_k;
            const size_t idx_ym = cur_i * cur.zy_stride + (cur_j-1) * cur.z_stride + cur_k;
            const size_t idx_zp = cur_i * cur.zy_stride + cur_j * cur.z_stride + (cur_k+1);
            const size_t idx_zm = cur_i * cur.zy_stride + cur_j * cur.z_stride + (cur_k-1);

            double divB = (cur.h_wBx[2*idx_xp + 1] - cur.h_wBx[2*idx_xm + 1]) / (2.0 * DX) +
                            (cur.h_ByBz[2*idx_yp] - cur.h_ByBz[2*idx_ym]) / (2.0 * DY) +
                            (cur.h_ByBz[2*idx_zp + 1] - cur.h_ByBz[2*idx_zm + 1]) / (2.0 * DZ);

                            double abs_divB = std::abs(divB);
            local_max_divB = std::max(local_max_divB, abs_divB);

            long double y = static_cast<long double>(abs_divB) - c;
            long double t = divB_sum + y;
            c = (t - divB_sum) - y;
            divB_sum = t;
        }}}
    }}}

    MPI_Allreduce(&local_max_divB, &max_divB, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&local_fault, &positivity_fault, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    double local_sum_divB = static_cast<double>(divB_sum);
    double global_sum_divB = 0.0;
    MPI_Allreduce(&local_sum_divB, &global_sum_divB, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    mean_divB = global_sum_divB / static_cast<double>(NB_X * NB_Y * NB_Z);
}

static double verify_state(double initial_invariants[5], const vector<vector<vector<sub_domain>>> &subdomains, const size_t it, const double t, double DX, double DY, double DZ) {
    double current_invariants[5];
    compute_global_invariants(subdomains, current_invariants);

    double max_divB = 0.0, mean_divB = 0.0;
    int pos_fault = 0;
    compute_divergence_and_positivity(subdomains, DX, DY, DZ, max_divB, mean_divB, pos_fault);

    if (pos_fault) {
        if (rank == 0) fprintf(stderr, "FATAL: Positivity violation detected (rho <= 0 or E <= 0) at it=%lu, t=%.4e\n", it, t);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    if (rank == 0) {
        double domain_vol = double(NB_X * NB_Y * NB_Z);
        double mass_change = fabs(initial_invariants[0] - current_invariants[0]) / domain_vol;
        double energy_change = fabs(initial_invariants[1] - current_invariants[1]) / domain_vol;

        printf("[it=%4lu] t=%.4e\n", it, t);
        printf("  -> Mass        : %.7e (Change: %.1e)\n", current_invariants[0], mass_change);
        printf("  -> Total Energy: %.7e (Change: %.1e)\n", current_invariants[1], energy_change);
        printf("  -> Momentum    : Px=%.3e, Py=%.3e, Pz=%.3e\n", current_invariants[2], current_invariants[3], current_invariants[4]);
        printf("  -> Div(B) Error: L_inf=%.3e, L_1=%.3e\n", max_divB, mean_divB);

        return mass_change;
    }
    return 0.0;
}

static inline void bc_update(std::vector<DATATYPE> &bc, size_t bc_write_idx, DATATYPE U_rho, DATATYPE U_E,
                             DATATYPE U_u, DATATYPE U_v, DATATYPE U_w, DATATYPE U_Bx, DATATYPE U_By,
                             DATATYPE U_Bz)
{
    bc[bc_write_idx + ID] = U_rho;
    bc[bc_write_idx + IP] = U_E;
    bc[bc_write_idx + IU] = U_u;
    bc[bc_write_idx + IV] = U_v;
    bc[bc_write_idx + IW] = U_w;
    bc[bc_write_idx + BX] = U_Bx;
    bc[bc_write_idx + BY] = U_By;
    bc[bc_write_idx + BZ] = U_Bz;
}

static inline void set_blast(sub_domain &cur, const size_t index, DATATYPE &U_rho, DATATYPE &U_p,
                             DATATYPE &U_ux, DATATYPE &U_uy, DATATYPE &U_uz, DATATYPE &U_Bx, DATATYPE &U_By,
                             DATATYPE &U_Bz, DATATYPE &Q_rho, DATATYPE &Q_p, DATATYPE &Q_ux, DATATYPE &Q_uy,
                             DATATYPE &Q_uz, DATATYPE &Q_Bx, DATATYPE &Q_By, DATATYPE &Q_Bz,
                             const DATATYPE u_inside, const DATATYPE u_outside,
                             const DATATYPE p_inside, const DATATYPE p_outside, const DATATYPE default_ux,
                             const DATATYPE default_uy, const DATATYPE default_uz, const DATATYPE default_Bx,
                             const DATATYPE default_By, const DATATYPE default_Bz, const DATATYPE gamma_minus_one,
                             const DATATYPE distance, const DATATYPE radius)
{
    U_rho = (distance <= radius ? u_inside : u_outside);
    U_p   = (distance <= radius ? p_inside : p_outside);
    U_ux  = default_ux;
    U_uy  = default_uy;
    U_uz  = default_uz;
    U_Bx  = default_Bx;
    U_By  = default_By;
    U_Bz  = default_Bz;

    Q_rho = U_rho;
    Q_p = U_p / gamma_minus_one /* énergie interne */ +
          HALF * U_rho * (U_ux*U_ux + U_uy*U_uy + U_uz*U_uz) /* énergie cinétique */ +
          HALF * (U_Bx*U_Bx + U_By*U_By + U_Bz*U_Bz); /* énergie magnétique */
    Q_ux = U_ux * U_rho;
    Q_uy = U_uy * U_rho;
    Q_uz = U_uz * U_rho;
    Q_Bx = U_Bx;
    Q_By = U_By;
    Q_Bz = U_Bz;

    cur.h_rhoE[2*index] = Q_rho;
    cur.h_rhoE[2*index + 1] = Q_p;
    cur.h_uv  [2*index] = Q_ux;
    cur.h_uv  [2*index + 1] = Q_uy;
    cur.h_wBx [2*index] = Q_uz;
    cur.h_wBx [2*index + 1] = Q_Bx;
    cur.h_ByBz[2*index] = Q_By;
    cur.h_ByBz[2*index + 1] = Q_Bz;
}

static inline void set_orszag_Tang(sub_domain &cur, const size_t index, DATATYPE &U_rho, DATATYPE &U_p,
                                   DATATYPE &U_ux, DATATYPE &U_uy, DATATYPE &U_uz, DATATYPE &U_Bx, DATATYPE &U_By,
                                   DATATYPE &U_Bz, DATATYPE &Q_rho, DATATYPE &Q_p, DATATYPE &Q_ux, DATATYPE &Q_uy,
                                   DATATYPE &Q_uz, DATATYPE &Q_Bx, DATATYPE &Q_By, DATATYPE &Q_Bz,
                                   const DATATYPE ii, const DATATYPE jj, const DATATYPE kk,
                                   const DATATYPE gamma_minus_one, const DATATYPE pi, const DATATYPE b0) {
    U_rho = LITERAL(25.0) / (LITERAL(36.0) * pi);
    U_p = LITERAL(5.0) / (LITERAL(12.0) * pi);
    U_ux = -sin(TWO * pi * jj);
    U_uy = sin(TWO * pi * ii);
    U_uz = ZERO;
    U_Bx = -b0 * sin(TWO * pi * jj);
    U_By = b0 * sin(FOUR * pi * ii);
    U_Bz = ZERO;

    Q_rho = U_rho;
    Q_p = U_p / gamma_minus_one /* énergie interne */ +
          HALF * U_rho * (U_ux*U_ux + U_uy*U_uy + U_uz*U_uz) /* énergie cinétique */ +
          HALF * (U_Bx*U_Bx + U_By*U_By + U_Bz*U_Bz); /* énergie magnétique */
    Q_ux = U_ux * U_rho;
    Q_uy = U_uy * U_rho;
    Q_uz = U_uz * U_rho;
    Q_Bx = U_Bx;
    Q_By = U_By;
    Q_Bz = U_Bz;

    cur.h_rhoE[2*index]     = Q_rho;
    cur.h_rhoE[2*index + 1] = Q_p;
    cur.h_uv  [2*index]     = Q_ux;
    cur.h_uv  [2*index + 1] = Q_uy;
    cur.h_wBx [2*index]     = Q_uz;
    cur.h_wBx [2*index + 1] = Q_Bx;
    cur.h_ByBz[2*index]     = Q_By;
    cur.h_ByBz[2*index + 1] = Q_Bz;
}

static void set_init_conditions_diffusion(sub_domain &cur, const size_t base_i, const size_t base_j,
                                          const size_t base_k, const DATATYPE u_inside, const DATATYPE u_outside,
                                          const DATATYPE p_inside, const DATATYPE p_outside,
                                          const DATATYPE default_ux, const DATATYPE default_uy,
                                          const DATATYPE default_uz, const DATATYPE default_Bx,
                                          const DATATYPE default_By, const DATATYPE default_Bz, DATATYPE &min_Dt,
                                          const DATATYPE C_min, const DATATYPE gamma)
{
    // Init condition : a very dense circle 1/4 the size of the simulation at its center
    // const size_t x_stride = NB_X + 2;
    const size_t y_stride = NB_Y + 2;
    const size_t z_stride = NB_Z + 2;
    const size_t zy_stride = z_stride * y_stride;

    min_Dt = LITERAL(1e20);
    // double max_speed = 0.0;
    const DATATYPE gamma_minus_one = gamma - ONE;

    // const double center_x = double(NB_X + 1) / 2.0;
    // const double center_y = double(NB_Y + 1) / 2.0;
    // const double center_z = double(NB_Z + 1) / 2.0;
    // const double radius = std::min({ center_x, center_y, center_z }) / 3;

    constexpr double pi = 3.141592653589793;
    const DATATYPE b0 = ONE/(sqrt(FOUR*pi));

    for (size_t cur_i = 0; cur_i < cur.nb_x; ++cur_i) {
        for (size_t cur_j = 0; cur_j < cur.nb_y; ++cur_j) {
            for (size_t cur_k = 0; cur_k < cur.nb_z; ++cur_k) {
                const size_t i = base_i + cur_i + ghost_size;
                const size_t j = base_j + cur_j + ghost_size;
                const size_t k = base_k + cur_k + ghost_size;
                const size_t local_sd_index = (cur_i+1) * cur.zy_stride + (cur_j+1) * cur.z_stride + (cur_k+1);
                DATATYPE U_rho, U_ux, U_uy, U_uz, U_p, U_Bx, U_By, U_Bz;
                DATATYPE Q_rho, inv_Q_rho, Q_ux, Q_uy, Q_uz, Q_p, Q_Bx, Q_By, Q_Bz;

                // /* Blast init */
                // double distance = sqrt((double(i) - center_x) * (double(i) - center_x) +
                //                          (double(j) - center_y) * (double(j) - center_y) +
                //                          (double(k) - center_z) * (double(k) - center_z));
                // set_blast(cur, local_sd_index, U_rho, U_p, U_ux, U_uy, U_uz, U_Bx, U_By, U_Bz, Q_rho, Q_p,
                //           Q_ux, Q_uy, Q_uz, Q_Bx, Q_By, Q_Bz, u_inside, u_outside,
                //           p_inside, p_outside, default_ux, default_uy, default_uz, default_Bx, default_By,
                //           default_Bz, gamma_minus_one, distance, radius);

                /* Orsazg Tang init */
                // Mapping cell centers to the [-0.5, 0.5) range
                double ii = (double(i) - 0.5) / double(NB_X) - 0.5;
                double jj = (double(j) - 0.5) / double(NB_Y) - 0.5;
                double kk = (double(k) - 0.5) / double(NB_Z) - 0.5;

                set_orszag_Tang(cur, local_sd_index, U_rho, U_p, U_ux, U_uy, U_uz, U_Bx, U_By, U_Bz, Q_rho, Q_p,
                                Q_ux, Q_uy, Q_uz, Q_Bx, Q_By, Q_Bz, ii, jj, kk, gamma_minus_one, pi, b0);

                // Compute BC 
                const size_t row_pos = cur_i;
                const size_t col_pos = cur_j;
                const size_t dep_pos = cur_k;

                bool is_xmin_wall = (row_pos == 0);
                bool is_xmax_wall = (row_pos == cur.nb_x - 1);
                bool is_ymin_wall = (col_pos == 0);
                bool is_ymax_wall = (col_pos == cur.nb_y - 1);
                bool is_zmin_wall = (dep_pos == 0);
                bool is_zmax_wall = (dep_pos == cur.nb_z - 1);

                if (is_xmin_wall) {
                    size_t off = NBVAR * (col_pos * cur.nb_z + dep_pos);
                    auto &bc = cur.h_BC[bc_side_idx(BC_side::XMIN)];
                    bc_update(bc, off, Q_rho, Q_p, Q_ux, Q_uy, Q_uz, Q_Bx, Q_By, Q_Bz);
                }
                if (is_xmax_wall) {
                    size_t off = NBVAR * (col_pos * cur.nb_z + dep_pos);
                    auto &bc = cur.h_BC[bc_side_idx(BC_side::XMAX)];
                    bc_update(bc, off, Q_rho, Q_p, Q_ux, Q_uy, Q_uz, Q_Bx, Q_By, Q_Bz);
                }
                if (is_ymin_wall) {
                    size_t off = NBVAR * (row_pos * cur.nb_z + dep_pos);
                    auto &bc = cur.h_BC[bc_side_idx(BC_side::YMIN)];
                    bc_update(bc, off, Q_rho, Q_p, Q_ux, Q_uy, Q_uz, Q_Bx, Q_By, Q_Bz);
                }
                if (is_ymax_wall) {
                    size_t off = NBVAR * (row_pos * cur.nb_z + dep_pos);
                    auto &bc = cur.h_BC[bc_side_idx(BC_side::YMAX)];
                    bc_update(bc, off, Q_rho, Q_p, Q_ux, Q_uy, Q_uz, Q_Bx, Q_By, Q_Bz);
                }
                if (is_zmin_wall) {
                    size_t off = NBVAR * (row_pos * cur.nb_y + col_pos);
                    auto &bc = cur.h_BC[bc_side_idx(BC_side::ZMIN)];
                    bc_update(bc, off, Q_rho, Q_p, Q_ux, Q_uy, Q_uz, Q_Bx, Q_By, Q_Bz);
                }
                if (is_zmax_wall) {
                    size_t off = NBVAR * (row_pos * cur.nb_y + col_pos);
                    auto &bc = cur.h_BC[bc_side_idx(BC_side::ZMAX)];
                    bc_update(bc, off, Q_rho, Q_p, Q_ux, Q_uy, Q_uz, Q_Bx, Q_By, Q_Bz);
                }

                // Compute first Dt
                // Primitive variables (the setup functions return them in U_*)
                Q_rho = U_rho;
                inv_Q_rho = ONE / Q_rho;
                Q_ux = U_ux;
                Q_uy = U_uy;
                Q_uz = U_uz;
                
                Q_Bx = U_Bx;
                Q_By = U_By;
                Q_Bz = U_Bz;

                double temp_e_int = Q_ux*Q_ux + Q_uy*Q_uy + Q_uz*Q_uz;
                double B_squared = Q_Bx*Q_Bx + Q_By*Q_By + Q_Bz*Q_Bz;
                Q_p = U_p;

                // Compute Alfvén speed
                double v_A_squared = B_squared * inv_Q_rho;

                // Compute fast magnetosonic speed
                double c_s_squared = gamma * Q_p * inv_Q_rho;
                // double term = sqrt((c_s_squared+v_A_squared) * (c_s_squared+v_A_squared) - 4 * c_s_squared*v_A_squared);
                // double c_f = sqrt(HALF * (c_s_squared + v_A_squared + term));
                double c_f = sqrt(/* HALF * */ (c_s_squared + v_A_squared /* + term */));

                // Compute Dt
                // double abs_ux = std::abs(Q_ux);
                // double abs_uy = std::abs(Q_uy);
                // double abs_uz = std::abs(Q_uz);
                // double local_Dt = C * MIN(DX / (c_f + abs_ux), MIN(DY / (c_f + abs_uy), DZ / (c_f + abs_uz)));

                double Unorm = sqrt(temp_e_int);
                double speed = c_f + Unorm;
                double local_Dt = C_min / speed;

                // if (speed > max_speed) max_speed = speed;
                // max_speed = std::max(speed, max_speed);
                min_Dt = std::min(min_Dt, local_Dt);
            }
        }
    }
}

static void exchange_bc_separate(vector<vector<vector<sub_domain>>> &subdomains, const size_t it, it_timers_t* T) {
    // Dense tag packing avoids MPI_TAG_UB overflow
    auto tag = [](BC_side side, size_t sd_index) {
        return static_cast<int>(side) + 6 * static_cast<int>(sd_index);
    };

    stopwatch sw_mpi_exchange1; sw_mpi_exchange1.start();
    MPI_Barrier(MPI_COMM_WORLD);

    std::vector<MPI_Request> requests;
    requests.reserve(NB_SUBDOMAINS_X * NB_SUBDOMAINS_Y * NB_SUBDOMAINS_Z * 12);

    struct NeighborInfo { size_t i, j, k, idx; int rank; };
    auto get_neighbor = [&](size_t i, size_t j, size_t k, int di, int dj, int dk) -> NeighborInfo {
        size_t ni = (i + di + NB_SUBDOMAINS_X) % NB_SUBDOMAINS_X;
        size_t nj = (j + dj + NB_SUBDOMAINS_Y) % NB_SUBDOMAINS_Y;
        size_t nk = (k + dk + NB_SUBDOMAINS_Z) % NB_SUBDOMAINS_Z;
        size_t idx = (ni * NB_SUBDOMAINS_Y + nj) * NB_SUBDOMAINS_Z + nk;
        return {ni, nj, nk, idx, static_cast<int>(idx % nprocs)};
    };

    for (size_t sd_i = 0; sd_i < NB_SUBDOMAINS_X; ++sd_i) {
    for (size_t sd_j = 0; sd_j < NB_SUBDOMAINS_Y; ++sd_j) {
    for (size_t sd_k = 0; sd_k < NB_SUBDOMAINS_Z; ++sd_k) {
        const size_t sd_index = (sd_i * NB_SUBDOMAINS_Y + sd_j) * NB_SUBDOMAINS_Z + sd_k;
        if (rank != static_cast<int>(sd_index % nprocs)) continue;
        
        sub_domain &cur = subdomains[sd_i][sd_j][sd_k];

        NeighborInfo n_L = get_neighbor(sd_i, sd_j, sd_k, -1,  0,  0);
        NeighborInfo n_R = get_neighbor(sd_i, sd_j, sd_k,  1,  0,  0);
        NeighborInfo n_B = get_neighbor(sd_i, sd_j, sd_k,  0, -1,  0);
        NeighborInfo n_T = get_neighbor(sd_i, sd_j, sd_k,  0,  1,  0);
        NeighborInfo n_F = get_neighbor(sd_i, sd_j, sd_k,  0,  0, -1);
        NeighborInfo n_A = get_neighbor(sd_i, sd_j, sd_k,  0,  0,  1);

        // --- X-AXIS ---
        if (n_L.rank == rank) {
            if (it == 0) {
                const auto& src = subdomains[n_L.i][n_L.j][n_L.k].h_BC[1]; // XMAX
                std::copy(src.begin(), src.end(), cur.h_recv_BC[0].begin());
            }
        } else {
            requests.emplace_back();
            MPI_Isend(cur.h_BC[0].data(), cur.bc_elements(BC_side::XMIN) * NBVAR, MPI_DATATYPE, n_L.rank,
                        tag(BC_side::XMIN, sd_index), MPI_COMM_WORLD, &requests.back());
            requests.emplace_back();
            MPI_Irecv(cur.h_recv_BC[0].data(), cur.h_recv_BC[0].size(), MPI_DATATYPE, n_L.rank,
                        tag(BC_side::XMAX, n_L.idx), MPI_COMM_WORLD, &requests.back());
        }

        if (n_R.rank == rank) {
            if (it == 0) {
                const auto& src = subdomains[n_R.i][n_R.j][n_R.k].h_BC[0]; // XMIN
                std::copy(src.begin(), src.end(), cur.h_recv_BC[1].begin());
            }
        } else {
            requests.emplace_back();
            MPI_Isend(cur.h_BC[1].data(), cur.bc_elements(BC_side::XMAX) * NBVAR, MPI_DATATYPE, n_R.rank,
                        tag(BC_side::XMAX, sd_index), MPI_COMM_WORLD, &requests.back());
            requests.emplace_back();
            MPI_Irecv(cur.h_recv_BC[1].data(), cur.h_recv_BC[1].size(), MPI_DATATYPE, n_R.rank,
                        tag(BC_side::XMIN, n_R.idx), MPI_COMM_WORLD, &requests.back());
        }

        // --- Y-AXIS ---
        if (n_B.rank == rank) {
            if (it == 0) {
                const auto& src = subdomains[n_B.i][n_B.j][n_B.k].h_BC[3]; // YMAX
                std::copy(src.begin(), src.end(), cur.h_recv_BC[2].begin());
            }
        } else {
            requests.emplace_back();
            MPI_Isend(cur.h_BC[2].data(), cur.bc_elements(BC_side::YMIN) * NBVAR, MPI_DATATYPE, n_B.rank,
                        tag(BC_side::YMIN, sd_index), MPI_COMM_WORLD, &requests.back());
            requests.emplace_back();
            MPI_Irecv(cur.h_recv_BC[2].data(), cur.h_recv_BC[2].size(), MPI_DATATYPE, n_B.rank,
                        tag(BC_side::YMAX, n_B.idx), MPI_COMM_WORLD, &requests.back());
        }

        if (n_T.rank == rank) {
            if (it == 0) {
                const auto& src = subdomains[n_T.i][n_T.j][n_T.k].h_BC[2]; // YMIN
                std::copy(src.begin(), src.end(), cur.h_recv_BC[3].begin());
            }
        } else {
            requests.emplace_back();
            MPI_Isend(cur.h_BC[3].data(), cur.bc_elements(BC_side::YMAX) * NBVAR, MPI_DATATYPE, n_T.rank,
                        tag(BC_side::YMAX, sd_index), MPI_COMM_WORLD, &requests.back());
            requests.emplace_back();
            MPI_Irecv(cur.h_recv_BC[3].data(), cur.h_recv_BC[3].size(), MPI_DATATYPE, n_T.rank,
                        tag(BC_side::YMIN, n_T.idx), MPI_COMM_WORLD, &requests.back());
        }

        // --- Z-AXIS ---
        if (n_F.rank == rank) {
            if (it == 0) {
                const auto& src = subdomains[n_F.i][n_F.j][n_F.k].h_BC[5]; // ZMAX
                std::copy(src.begin(), src.end(), cur.h_recv_BC[4].begin());
            }
        } else {
            requests.emplace_back();
            MPI_Isend(cur.h_BC[4].data(), cur.bc_elements(BC_side::ZMIN) * NBVAR, MPI_DATATYPE, n_F.rank,
                        tag(BC_side::ZMIN, sd_index), MPI_COMM_WORLD, &requests.back());
            requests.emplace_back();
            MPI_Irecv(cur.h_recv_BC[4].data(), cur.h_recv_BC[4].size(), MPI_DATATYPE, n_F.rank,
                        tag(BC_side::ZMAX, n_F.idx), MPI_COMM_WORLD, &requests.back());
        }

        if (n_A.rank == rank) {
            if (it == 0) {
                const auto& src = subdomains[n_A.i][n_A.j][n_A.k].h_BC[4]; // ZMIN
                std::copy(src.begin(), src.end(), cur.h_recv_BC[5].begin());
            }
        } else {
            requests.emplace_back();
            MPI_Isend(cur.h_BC[5].data(), cur.bc_elements(BC_side::ZMAX) * NBVAR, MPI_DATATYPE, n_A.rank,
                        tag(BC_side::ZMAX, sd_index), MPI_COMM_WORLD, &requests.back());
            requests.emplace_back();
            MPI_Irecv(cur.h_recv_BC[5].data(), cur.h_recv_BC[5].size(), MPI_DATATYPE, n_A.rank,
                        tag(BC_side::ZMIN, n_A.idx), MPI_COMM_WORLD, &requests.back());
        }}}
    }

    if (!requests.empty()) MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
    MPI_Barrier(MPI_COMM_WORLD);
    T->mpi_exchange1 = sw_mpi_exchange1.stop();
    
    stopwatch sw_mpi_exchange2; sw_mpi_exchange2.start();
    MPI_Barrier(MPI_COMM_WORLD);
    // Local swap of pointers handles assignment cleanly
    for (size_t sd_i = 0; sd_i < NB_SUBDOMAINS_X; ++sd_i) {
    for (size_t sd_j = 0; sd_j < NB_SUBDOMAINS_Y; ++sd_j) {
    for (size_t sd_k = 0; sd_k < NB_SUBDOMAINS_Z; ++sd_k) {
        const size_t sd_index = (sd_i * NB_SUBDOMAINS_Y + sd_j) * NB_SUBDOMAINS_Z + sd_k;
        if (rank != static_cast<int>(sd_index % nprocs)) continue;
        NeighborInfo n_L = get_neighbor(sd_i, sd_j, sd_k, -1, 0, 0);
        NeighborInfo n_R = get_neighbor(sd_i, sd_j, sd_k, 1, 0, 0);
        NeighborInfo n_B = get_neighbor(sd_i, sd_j, sd_k, 0, -1, 0);
        NeighborInfo n_T = get_neighbor(sd_i, sd_j, sd_k, 0, 1, 0);
        NeighborInfo n_F = get_neighbor(sd_i, sd_j, sd_k, 0, 0, -1);
        NeighborInfo n_A = get_neighbor(sd_i, sd_j, sd_k, 0, 0, 1);

        if (it == 0 || n_L.rank != rank) std::swap(subdomains[sd_i][sd_j][sd_k].h_BC[0], subdomains[sd_i][sd_j][sd_k].h_recv_BC[0]);
        if (it == 0 || n_R.rank != rank) std::swap(subdomains[sd_i][sd_j][sd_k].h_BC[1], subdomains[sd_i][sd_j][sd_k].h_recv_BC[1]);
        if (it == 0 || n_B.rank != rank) std::swap(subdomains[sd_i][sd_j][sd_k].h_BC[2], subdomains[sd_i][sd_j][sd_k].h_recv_BC[2]);
        if (it == 0 || n_T.rank != rank) std::swap(subdomains[sd_i][sd_j][sd_k].h_BC[3], subdomains[sd_i][sd_j][sd_k].h_recv_BC[3]);
        if (it == 0 || n_F.rank != rank) std::swap(subdomains[sd_i][sd_j][sd_k].h_BC[4], subdomains[sd_i][sd_j][sd_k].h_recv_BC[4]);
        if (it == 0 || n_A.rank != rank) std::swap(subdomains[sd_i][sd_j][sd_k].h_BC[5], subdomains[sd_i][sd_j][sd_k].h_recv_BC[5]);
    }}}
    MPI_Barrier(MPI_COMM_WORLD);
    T->mpi_exchange2 = sw_mpi_exchange2.stop();

    stopwatch sw_mpi_exchange3; sw_mpi_exchange3.start();
    MPI_Barrier(MPI_COMM_WORLD);
    if (it > 0) {
        for (size_t sd_i = 0; sd_i < NB_SUBDOMAINS_X; ++sd_i) {
        for (size_t sd_j = 0; sd_j < NB_SUBDOMAINS_Y; ++sd_j) {
        for (size_t sd_k = 0; sd_k < NB_SUBDOMAINS_Z; ++sd_k) {
            const size_t sd_index = (sd_i * NB_SUBDOMAINS_Y + sd_j) * NB_SUBDOMAINS_Z + sd_k;
            if (rank != static_cast<int>(sd_index % nprocs)) continue;
            sub_domain &cur = subdomains[sd_i][sd_j][sd_k];
            NeighborInfo n_R = get_neighbor(sd_i, sd_j, sd_k, 1, 0, 0);
            NeighborInfo n_T = get_neighbor(sd_i, sd_j, sd_k, 0, 1, 0);
            NeighborInfo n_A = get_neighbor(sd_i, sd_j, sd_k, 0, 0, 1);

            if (n_R.rank == rank) std::swap(cur.d_BC[1], subdomains[n_R.i][n_R.j][n_R.k].d_BC[0]);
            if (n_T.rank == rank) std::swap(cur.d_BC[3], subdomains[n_T.i][n_T.j][n_T.k].d_BC[2]);
            if (n_A.rank == rank) std::swap(cur.d_BC[5], subdomains[n_A.i][n_A.j][n_A.k].d_BC[4]);
        }}}
    }
    MPI_Barrier(MPI_COMM_WORLD);
    T->mpi_exchange3 = sw_mpi_exchange3.stop();
}

int main(int argc, char *argv[]) {
#if FPGA_HARDWARE
    ALLOC_STRAT = 1; 
#else
    ALLOC_STRAT = 2;
#endif

    /* Argument parsing */
    const char *short_options = "a:j:k:l:x:y:z:t:i:o:w:hn";
    const struct option long_options[] = { { "alloc_strat", required_argument, nullptr, 'a' },
                                           { "sdx", required_argument, nullptr, 'j' },
                                           { "sdy", required_argument, nullptr, 'k' },
                                           { "sdz", required_argument, nullptr, 'l' },
                                           { "x_points", required_argument, nullptr, 'x' },
                                           { "y_points", required_argument, nullptr, 'y' },
                                           { "z_points", required_argument, nullptr, 'z' },
                                           { "max_time", required_argument, nullptr, 't' },
                                           { "max_iterations", required_argument, nullptr, 'i' },
                                           { "output_filename", required_argument, nullptr, 'o' },
                                           { "write_interval", required_argument, nullptr, 'w' },
                                           { "help", no_argument, nullptr, 'h' },
                                           { "no_write", no_argument, nullptr, 'n' },
                                           { nullptr, 0, nullptr, 0 } };

    int option;
    while ((option = getopt_long_only(argc, argv, short_options, long_options, nullptr)) != -1) {
        switch (option) {
            case 'a': ALLOC_STRAT = stoi(optarg); break;
            case 'h': return print_usage(argv[0]);
            case 'j': NB_SUBDOMAINS_X = size_t(stoi(optarg)); break;
            case 'k': NB_SUBDOMAINS_Y = size_t(stoi(optarg)); break;
            case 'l': NB_SUBDOMAINS_Z = size_t(stoi(optarg)); break;
            case 'x': NB_X = size_t(stoi(optarg)); break;
            case 'y': NB_Y = size_t(stoi(optarg)); break;
            case 'z': NB_Z = size_t(stoi(optarg)); break;
            case 't': MAX_T = atof(optarg); break;
            case 'i': MAX_IT = size_t(stoi(optarg)); break;
            case 'o': out_filename = string(optarg); break;
            case 'w': write_interval = size_t(stoi(optarg)); break;
            case 'n': disable_write = true; break;
            default: cerr << "Unknown option\n"; return 1;
        }
    }

    /* MPI init */
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    // Variables for reporting that must survive the FPGA scope
    vector<it_timers_t> timers;
    double initial_mass = 0.0;
    double initial_invariants[5] = {0.0};
    double final_mass_change = 0.0;

    // "Hoist" variables to outer scope so they are visible after the block
    struct timespec simu_t1, simu_t2; 
    double global_mem_gb = 0.0;
    double needed_mem_gb = 0.0;
    size_t needed_cache_size = 0;
    size_t arrays_count = 2 * NBVAR;

    // --- SAFETY SCOPE: Enclose FPGA Context Lifetime ---
    {
        #if defined(FPGA_HARDWARE)
            auto selector = sycl::ext::intel::fpga_selector_v;
        #elif defined(FPGA_EMULATOR)
            auto selector = sycl::ext::intel::fpga_emulator_selector_v;
        #else
            auto selector = sycl::default_selector_v;
        #endif

        printf("[rank %d] Allocating queue...\n", rank);
        stopwatch sw_allocation; sw_allocation.start();

        auto queue = sycl::ext::pc2::mpi_queue(selector);

        printf("[rank %d] Allocation done in %.3f seconds.\n", rank, sw_allocation.stop() / 1e6);

        auto device = queue.get_device();

        single_device_mode = (nprocs == 1);
        if (!single_device_mode && (NB_SUBDOMAINS_X * NB_SUBDOMAINS_Y * NB_SUBDOMAINS_Z != (size_t)nprocs)) {
            if (rank == 0) {
                fprintf(stderr, "Error: MPI Ranks (%d) does not match Domain Decomposition Geometry (%lux%lux%lu = %lu)\n", 
                        nprocs, NB_SUBDOMAINS_X, NB_SUBDOMAINS_Y, NB_SUBDOMAINS_Z, NB_SUBDOMAINS_X*NB_SUBDOMAINS_Y*NB_SUBDOMAINS_Z);
                fprintf(stderr, "Use -j (sdx), -k (sdy) and -l (sdz) to set dimensions.\n");
            }
        }


        /* Code */
        const DATATYPE DX = ONE / static_cast<DATATYPE>(NB_X);
        const DATATYPE DY = ONE / static_cast<DATATYPE>(NB_Y);
        const DATATYPE DZ = ONE / static_cast<DATATYPE>(NB_Z);
        const DATATYPE min_spacing = std::min({ DX, DY, DZ });

        std::ostringstream buffer;

        // Print configuration & ensure enough cache
        if (rank == 0) {
            buffer << "Configuration : \n"
                << "  Using Finite Volume method\n"
                << "  Spatial Points X axis (nb_x)  : " << NB_X << "\n"
                << "  Spatial Points Y axis (nb_y)  : " << NB_Y << "\n"
                << "  Spatial Points Z axis (nb_z)  : " << NB_Z << "\n"
                << "  Max Timestep (max_t)          : " << MAX_T << "\n"
                << "  Max iterations (max_it)       : " << MAX_IT << "\n"
                << "  Step in x (dx)                : " << DX << "\n"
                << "  Step in y (dy)                : " << DY << "\n"
                << "  Step in z (dz)                : " << DZ << "\n";

            if (write_interval) buffer << "  Write interval                : " << write_interval << "\n";
            if (disable_write) buffer  << "  File Output                   : DISABLED (-n)\n";

            // Check cache size
            size_t max_sub_y = (NB_Y / NB_SUBDOMAINS_Y + (NB_Y % NB_SUBDOMAINS_Y));
            size_t max_sub_z = (NB_Z / NB_SUBDOMAINS_Z + (NB_Z % NB_SUBDOMAINS_Z));
            needed_cache_size = (max_sub_y + 2*ghost_size) * (max_sub_z + 2*ghost_size) + 1;
            buffer << "\n"
                << "  Device Max cache size (2*nb_y*nb_z)           : " << CACHE_SIZE << "\n"
                << "  Used cache size                               : " << needed_cache_size << "\n";
            cerr << buffer.str();
            buffer.str(""); buffer.clear();

            if (needed_cache_size > CACHE_SIZE) {
                buffer << "\nThis configuration can't run on FPGA : needed cache size exceeds the available one\n"
                    << " Max available : " << CACHE_SIZE        << " of (NB_Y + 2) * (NB_Z + 2) + 1\n"
                    << " Requested     : " << needed_cache_size << " of (" << NB_Y << " + 2) * (" << NB_Z << " + 2) + 1\n";
                cerr << buffer.str(); buffer.clear();
                exit(1);
            }
        }

        vector<vector<vector<sub_domain>>> subdomains;
        // Default
        size_t max_block_size = device.get_info<info::device::max_work_group_size>();
        size_t max_EU_count = device.get_info<info::device::max_compute_units>();

        // Mem
        constexpr size_t one_gb = size_t(1ULL << 30); // 1073741824
        const size_t global_mem_b = device.get_info<info::device::global_mem_size>();
            global_mem_gb = double(global_mem_b) / double(one_gb);
        const size_t base_align_bits = device.get_info<sycl::info::device::mem_base_addr_align>();
        const size_t page_sz = device.get_info<sycl::info::device::global_mem_cache_line_size>(); // in bytes
        
        // Dynamic hardware alignment query
        align_bytes = base_align_bits / 8;
        elems_per_align = std::max<size_t>(1, align_bytes / sizeof(DATATYPE));

        // Requirements
        size_t my_sub_nx = NB_X / NB_SUBDOMAINS_X + (NB_X % NB_SUBDOMAINS_X); 
        size_t my_sub_ny = NB_Y / NB_SUBDOMAINS_Y + (NB_Y % NB_SUBDOMAINS_Y);
        size_t my_sub_nz = NB_Z / NB_SUBDOMAINS_Z + (NB_Z % NB_SUBDOMAINS_Z);

        size_t local_subdomains_count = 0;
        for (size_t i = 0; i < NB_SUBDOMAINS_X * NB_SUBDOMAINS_Y * NB_SUBDOMAINS_Z; ++i) {
            if (rank == (int)(i % nprocs)) local_subdomains_count++;
        }

            const size_t domain_size = (my_sub_nx + 2*ghost_size) * (my_sub_ny + 2*ghost_size) * (my_sub_nz + 2*ghost_size);
            const size_t bytes_per_subdomain = sizeof(DATATYPE) * arrays_count * domain_size;
            const size_t total_bytes_needed = bytes_per_subdomain * local_subdomains_count;
            
            double per_subdomain_mem_gb = double(bytes_per_subdomain) / double(one_gb);
            needed_mem_gb = double(total_bytes_needed) / double(one_gb); // Update variable used for checks

            size_t theoretical_max_elems = 0;
            if (local_subdomains_count > 0) {
                const size_t safety_margin = 4 * 1024 * 1024; // 4 MB safety
                const size_t bc_elems_per_sub = 2 * (my_sub_ny * my_sub_nz + my_sub_nx * my_sub_nz + my_sub_nx * my_sub_ny);
                // NBVAR is implied as arrays_count/2. BCs are single buffered in this context calc or matching allocation logic?
                // Allocation logic uses: NBVAR * bc_elems * local_subdomains_count in the subtraction.
                const size_t nbvar = arrays_count / 2;
                const size_t total_bc_overhead_elems = nbvar * bc_elems_per_sub * local_subdomains_count;
                
                size_t avail_elems_total = (global_mem_b > safety_margin) ? (global_mem_b - safety_margin) / sizeof(DATATYPE) : 0;
                
                if (avail_elems_total > total_bc_overhead_elems) {
                    theoretical_max_elems = (avail_elems_total - total_bc_overhead_elems) / (arrays_count * local_subdomains_count);
                }
            }


        size_t max_device_elements = pad_to_align(domain_size);
        const size_t optimal_phase_shift_elements = 2048;

    #if FPGA_HARDWARE
        const size_t safety_margin_bytes = 4 * 1048576;
        const size_t available_elems = (global_mem_b - safety_margin_bytes) / sizeof(DATATYPE);
        const size_t bc_elems = 2 * (my_sub_ny * my_sub_nz + my_sub_nx * my_sub_nz + my_sub_nx * my_sub_ny);
        const size_t max_device_elements_raw = (available_elems - (NBVAR * bc_elems * local_subdomains_count) - 1) / (2 * NBVAR);

        if (local_subdomains_count > 1) ALLOC_STRAT = 3;
        if (ALLOC_STRAT == 1) max_device_elements = pad_to_align(max_device_elements_raw);
        else if (ALLOC_STRAT == 2) max_device_elements = pad_to_align(domain_size);
        else if (ALLOC_STRAT == 3) max_device_elements = pad_to_align(max_device_elements_raw / local_subdomains_count);
    #endif

        buffer << "[rank " << rank << "] Device: " << device.get_info<info::device::name>() << "\n"
                << "[rank " << rank << "] Max Work Group Size            : " << max_block_size << "\n"
                << "[rank " << rank << "] Max EUCount                    : " << max_EU_count << "\n"
                << "[rank " << rank << "] Required Alignment             : " << base_align_bits << " bits\n"
                << "[rank " << rank << "] Required Alignment             : " << align_bytes << " bytes\n"
                << "[rank " << rank << "] Cache Line Size                : " << page_sz << " bytes\n"
                << "[rank " << rank << "] Max Global Memory              : " << std::fixed << std::setprecision(2) << global_mem_gb << " GB\n"
                << "[rank " << rank << "] Local Subdomains Count         : " << local_subdomains_count << "\n"
                << "[rank " << rank << "] Estimated Mem (Per Subdomain)  : " << std::fixed << std::setprecision(2) << per_subdomain_mem_gb << " GB\n"
                << "[rank " << rank << "] Estimated Mem (Total)          : " << std::fixed << std::setprecision(2) << needed_mem_gb << " GB\n";
            if (needed_mem_gb > global_mem_gb) {
                buffer << "[rank " << rank << "] \033[1;31mWARNING: Total estimated memory exceeds device capacity!\033[0m\n";
            } else {
                buffer << "[rank " << rank << "] Memory Check                   : OK\n";
            }
            buffer << "[rank " << rank << "] Max Elements/Subdomain (Theoretical) : " << theoretical_max_elems << " (" << std::cbrt(theoretical_max_elems) << "³)" << "\n";

    #if FPGA_HARDWARE
                buffer << "[rank " << rank << "] Allocation Strategy            : Maximum (FPGA alignment)\n";
    #endif
                buffer << "[rank " << rank << "] Max device elements            : " << std::fixed << std::setprecision(2) << max_device_elements << "\n"
            << "\n";

        cerr << buffer.str();
        buffer.str(""); buffer.clear();

        // Check Mem
        int local_mem_ok = (needed_mem_gb <= global_mem_gb) ? 1 : 0;
        int global_mem_ok = 0;
        MPI_Allreduce(&local_mem_ok, &global_mem_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

        if (!global_mem_ok){
            if (needed_mem_gb > global_mem_gb) cerr << "[rank " << rank << "] Insufficient device memory. Needed: " << needed_mem_gb << " GB, Available: " << global_mem_gb << " GB\n";
            MPI_Finalize(); return 1;
        }


        // ==============
        // ==== Init ====
        // ==============


        // Init condition : a 100 times higher pressurized circle 1/4 the size of the simulation at its center
        constexpr DATATYPE u_inside = LITERAL(1.0), u_outside = LITERAL(1.2);
        constexpr DATATYPE p_inside = LITERAL(10.0), p_outside = LITERAL(0.1);
        constexpr DATATYPE default_ux = ZERO; // No initial x-velocity
        constexpr DATATYPE default_uy = ZERO; // No initial y-velocity
        constexpr DATATYPE default_uz = ZERO; // No initial z-velocity
        constexpr DATATYPE default_Bx = ZERO; // No initial magnetic x-velocity
        constexpr DATATYPE default_By = ZERO; // No initial magnetic y-velocity
        constexpr DATATYPE default_Bz = ZERO; // No initial magnetic z-velocity

        // Variable defines
        constexpr DATATYPE C = LITERAL(0.4);     // Hard define CFL condition to limit numeric scheme instabilities
        constexpr DATATYPE gamma = LITERAL(5.0) / LITERAL(3.0); // Heat capacity Ratio
        constexpr DATATYPE K = LITERAL(1.1);     // Safety factor

        constexpr DATATYPE gamma_minus_one = gamma - ONE;
        constexpr DATATYPE divgamma = ONE / gamma_minus_one;
        const DATATYPE C_min = C * min_spacing;

        // Global scope within main/simulation function
        DATATYPE Dt_local;                // Host-side, used by all ranks

        it_timers_t *T = nullptr;         // Ref to timers.back() - Only used on rank 0

        DATATYPE first_Dt = 1e20;

        // Create a 3D grid of subdomains - INITIALISATION
        SUBDOMAIN_SIZE_X = NB_X / NB_SUBDOMAINS_X;
        SUBDOMAIN_SIZE_Y = NB_Y / NB_SUBDOMAINS_Y;
        SUBDOMAIN_SIZE_Z = NB_Z / NB_SUBDOMAINS_Z;

        std::vector<sub_domain*> local_sds;
        
        // Domain Init
        for (size_t sd_i = 0; sd_i < NB_SUBDOMAINS_X; ++sd_i) {
            vector<vector<sub_domain>> plane;
            plane.reserve(NB_SUBDOMAINS_Y);
            for (size_t sd_j = 0; sd_j < NB_SUBDOMAINS_Y; ++sd_j) {
                vector<sub_domain> line;
                line.reserve(NB_SUBDOMAINS_Z);
                for (size_t sd_k = 0; sd_k < NB_SUBDOMAINS_Z; ++sd_k) {
                    size_t sd_index = sd_i * (NB_SUBDOMAINS_Y * NB_SUBDOMAINS_Z) + sd_j * NB_SUBDOMAINS_Z + sd_k;
                    if (rank != sd_index % nprocs) { line.emplace_back(queue); continue; }

                    size_t nb_x = SUBDOMAIN_SIZE_X + (sd_i == NB_SUBDOMAINS_X - 1 ? NB_X % NB_SUBDOMAINS_X : 0);
                    size_t nb_y = SUBDOMAIN_SIZE_Y + (sd_j == NB_SUBDOMAINS_Y - 1 ? NB_Y % NB_SUBDOMAINS_Y : 0);
                    size_t nb_z = SUBDOMAIN_SIZE_Z + (sd_k == NB_SUBDOMAINS_Z - 1 ? NB_Z % NB_SUBDOMAINS_Z : 0);

                    line.emplace_back(queue, nb_x, nb_y, nb_z, max_device_elements, optimal_phase_shift_elements, sd_i, sd_j, sd_k);
                }
                plane.push_back(std::move(line));
            }
            subdomains.push_back(std::move(plane));
        }

        for (size_t sd_i = 0; sd_i < NB_SUBDOMAINS_X; ++sd_i) {
            for (size_t sd_j = 0; sd_j < NB_SUBDOMAINS_Y; ++sd_j) {
                for (size_t sd_k = 0; sd_k < NB_SUBDOMAINS_Z; ++sd_k) {
                    size_t sd_index = sd_i * (NB_SUBDOMAINS_Y * NB_SUBDOMAINS_Z) + sd_j * NB_SUBDOMAINS_Z + sd_k;
                    if (rank == sd_index % nprocs) local_sds.push_back(&subdomains[sd_i][sd_j][sd_k]);
                }
            }
        }

        sycl::property_list prop{ sycl::ext::intel::experimental::property::usm::buffer_location(0) };
        if (ALLOC_STRAT == 3 && local_subdomains_count > 1) {
            struct SD_Mem {
                DATATYPE *d_r, *d_u, *d_w, *d_b, *d_rn, *d_un, *d_wn, *d_bn;
                DATATYPE *d_bc[6];
                DATATYPE *pad, *dt;
            };
            std::vector<SD_Mem> ms(local_subdomains_count);
            for (size_t i = 0; i < local_subdomains_count; ++i) {
                ms[i].d_r = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                ms[i].d_u = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                ms[i].d_w = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                ms[i].d_b = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
            }
            for (size_t i = 0; i < local_subdomains_count; ++i) {
                for (size_t idx : { 0, 2, 4 })
                    ms[i].d_bc[idx] = sycl::aligned_alloc_device<DATATYPE>(
                        align_bytes, pad_to_align(NBVAR * local_sds[i]->bc_lengths[idx]), queue, prop);
            }
            for (size_t i = 0; i < local_subdomains_count; ++i) {
                ms[i].pad = sycl::aligned_alloc_device<DATATYPE>(
                    align_bytes, pad_to_align(optimal_phase_shift_elements), queue, prop);
            }
            for (size_t i = 0; i < local_subdomains_count; ++i) {
                for (size_t idx : { 1, 3, 5 })
                    ms[i].d_bc[idx] = sycl::aligned_alloc_device<DATATYPE>(
                        align_bytes, pad_to_align(NBVAR * local_sds[i]->bc_lengths[idx]), queue, prop);
            }
            for (size_t i = 0; i < local_subdomains_count; ++i) {
                ms[i].d_rn = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                ms[i].d_un = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                ms[i].d_wn = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                ms[i].d_bn = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
            }
            for (size_t i = 0; i < local_subdomains_count; ++i) {
                ms[i].dt = sycl::aligned_alloc_device<DATATYPE>(align_bytes, pad_to_align(1), queue, prop);
            }
            for (size_t i = 0; i < local_subdomains_count; ++i) {
                local_sds[i]->attach_device_memory(ms[i].d_r, ms[i].d_u, ms[i].d_w, ms[i].d_b, ms[i].d_rn, ms[i].d_un,
                                                ms[i].d_wn, ms[i].d_bn, ms[i].d_bc, ms[i].pad, ms[i].dt);
            }
        }
        else {
            for (auto *sd : local_sds) {
                DATATYPE *d_r = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                DATATYPE *d_u = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                DATATYPE *d_w = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                DATATYPE *d_b = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                DATATYPE *d_bc[6];
                for (size_t idx : { 0, 2, 4 })
                    d_bc[idx] = sycl::aligned_alloc_device<DATATYPE>(
                        align_bytes, pad_to_align(NBVAR * sd->bc_lengths[idx]), queue, prop);
                DATATYPE *pad = sycl::aligned_alloc_device<DATATYPE>(
                    align_bytes, pad_to_align(optimal_phase_shift_elements), queue, prop);
                for (size_t idx : { 1, 3, 5 })
                    d_bc[idx] = sycl::aligned_alloc_device<DATATYPE>(
                        align_bytes, pad_to_align(NBVAR * sd->bc_lengths[idx]), queue, prop);
                DATATYPE *d_rn = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                DATATYPE *d_un = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                DATATYPE *d_wn = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                DATATYPE *d_bn = sycl::aligned_alloc_device<DATATYPE>(align_bytes, 2 * max_device_elements, queue, prop);
                DATATYPE *dt = sycl::aligned_alloc_device<DATATYPE>(align_bytes, pad_to_align(1), queue, prop);
                sd->attach_device_memory(d_r, d_u, d_w, d_b, d_rn, d_un, d_wn, d_bn, d_bc, pad, dt);
            }
        }

        size_t local_sd_idx = 0;
        for (size_t sd_i = 0; sd_i < NB_SUBDOMAINS_X; ++sd_i) {
            for (size_t sd_j = 0; sd_j < NB_SUBDOMAINS_Y; ++sd_j) {
                for (size_t sd_k = 0; sd_k < NB_SUBDOMAINS_Z; ++sd_k) {
                    size_t sd_index = sd_i * (NB_SUBDOMAINS_Y * NB_SUBDOMAINS_Z) + sd_j * NB_SUBDOMAINS_Z + sd_k;
                    if (rank == sd_index % nprocs) {
                        sub_domain *cur = local_sds[local_sd_idx++];
                        DATATYPE min_Dt;
                        set_init_conditions_diffusion(*cur, SUBDOMAIN_SIZE_X * sd_i, SUBDOMAIN_SIZE_Y * sd_j,
                                                    SUBDOMAIN_SIZE_Z * sd_k, u_inside, u_outside, p_inside,
                                                    p_outside, default_ux, default_uy, default_uz, default_Bx,
                                                    default_By, default_Bz, min_Dt, C_min, gamma);
                        queue.memcpy(cur->d_rhoE, cur->h_rhoE.data(), cur->buffer_size_bytes_2vars);
                        queue.memcpy(cur->d_uv  , cur->h_uv.data()  , cur->buffer_size_bytes_2vars);
                        queue.memcpy(cur->d_wBx , cur->h_wBx.data() , cur->buffer_size_bytes_2vars);
                        queue.memcpy(cur->d_ByBz, cur->h_ByBz.data(), cur->buffer_size_bytes_2vars);
                        queue.wait();

                        first_Dt = std::min(first_Dt, min_Dt);
                    }
                }
            }
        }

        // Gather all first_Dt, get the minimum and set it to Dt_local
        MPI_Allreduce(&first_Dt, &Dt_local, 1, MPI_DATATYPE, MPI_MIN, MPI_COMM_WORLD);

        initial_mass = compute_total_mass(subdomains);
        compute_global_invariants(subdomains, initial_invariants);

        if (rank == 0) {
            // buffer << "\nInit conditions : Diffusion of a 100 times higher pressurized circle at simulation center\n"
            //     << "  Default density      : " << u_inside << " inside, " << u_outside << " outside\n"
            //     << "  Default pression     : " << p_inside << " inside, " << p_outside << " outside\n"
            //     << "  Default u_x velocity : " << default_ux << "\n"
            //     << "  Default u_y velocity : " << default_uy << "\n";

            buffer << "\nInit conditions : Orszag-Tang vortex, uniform along z, gamma = " << gamma << "\n";

            cerr << buffer.str();

            // printf("\nInitial total mass       : %.7e\n\n", initial_mass);
            printf("\nInitial mass   : %.7e\n", initial_invariants[0]);
            printf("Initial energy : %.7e\n\n", initial_invariants[1]);
            printf("Initial Dt : %.2e\n", Dt_local);
        }

        if (write_interval && !disable_write) write_results(subdomains, 0, 0.0);

        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 0) clock_gettime(CLOCK_MONOTONIC, &simu_t1);

        double t = 0.0;
        size_t it = 0;
        bool final_it = false;
        bool bc_exchanged = false; // set when the div(B) check already ran the next exchange

        auto is_remote_boundary = [&](size_t i, size_t j, size_t k, BC_side side) -> bool {
            size_t ni = i, nj = j, nk = k;
            switch (side) {
                case BC_side::XMIN: ni = (i + NB_SUBDOMAINS_X - 1) % NB_SUBDOMAINS_X; break;
                case BC_side::XMAX: ni = (i + 1) % NB_SUBDOMAINS_X; break;
                case BC_side::YMIN: nj = (j + NB_SUBDOMAINS_Y - 1) % NB_SUBDOMAINS_Y; break;
                case BC_side::YMAX: nj = (j + 1) % NB_SUBDOMAINS_Y; break;
                case BC_side::ZMIN: nk = (k + NB_SUBDOMAINS_Z - 1) % NB_SUBDOMAINS_Z; break;
                case BC_side::ZMAX: nk = (k + 1) % NB_SUBDOMAINS_Z; break;
            }
            size_t idx = (ni * NB_SUBDOMAINS_Y + nj) * NB_SUBDOMAINS_Z + nk;
            return (static_cast<int>(idx % nprocs) != rank);
        };

        while (!final_it) {
            timers.emplace_back(it_timers_t{});
            T = &timers.back();

            stopwatch sw_device_to_host, sw_host_to_device, sw_mpi_exchange, sw_dt_retrieval, sw_device_swap, sw_mpi_barrier, sw_mpi_reduce, sw_io;
            stopwatch sw_total_usage;

            sw_total_usage.start();
 
            // If max timestep will be reached, round to that exact timestep for the last iteration.
            const bool last_by_time = (t + Dt_local >= MAX_T);
            const DATATYPE Dt_step = last_by_time ? DATATYPE(MAX_T - t) : Dt_local;
            const double t_next = last_by_time ? MAX_T : t + Dt_step;
 
            const DATATYPE DtDx = Dt_step / DX;
            const DATATYPE DtDy = Dt_step / DY;
            const DATATYPE DtDz = Dt_step / DZ;
 
            Dt_local = LITERAL(1e20); // Reset Dt_local for next Dt computation
            DATATYPE Dt_local_min = Dt_local;

            sw_mpi_exchange.start();
            if (!bc_exchanged) exchange_bc_separate(subdomains, it, T);
            bc_exchanged = false;
            T->mpi_exchange = sw_mpi_exchange.stop();


            for (auto* cur : local_sds) {
                // Send BC to device here.

                sw_host_to_device.start();
                // Copy BCs if we have neighbors OR first iteration
                for (size_t side = 0; side < cur->h_BC.size(); ++side) {
                    const auto bc_side = static_cast<BC_side>(side);
                    if (it == 0 || is_remote_boundary(cur->grid_i, cur->grid_j, cur->grid_k, bc_side)) {
                        const size_t bytes = cur->bc_bytes(bc_side);
                        queue.memcpy(cur->d_BC[side], cur->h_BC[side].data(), bytes);
                    }
                    queue.wait();
                }
                T->host_to_device += sw_host_to_device.stop();

                // printf("[rank %d] iteration #%ld - starting launcher [%lu][%lu][%lu] ...\n", rank, it, sd_i, sd_j, sd_k);
                stopwatch sw_compute; sw_compute.start();
                double fpga_hydro_compute =
                    launcher(cur->d_rhoE, cur->d_uv, cur->d_wBx, cur->d_ByBz, cur->d_rhoE_next, cur->d_uv_next,
                             cur->d_wBx_next, cur->d_ByBz_next, cur->d_BC[bc_side_idx(BC_side::XMIN)],
                             cur->d_BC[bc_side_idx(BC_side::XMAX)], cur->d_BC[bc_side_idx(BC_side::YMIN)],
                             cur->d_BC[bc_side_idx(BC_side::YMAX)], cur->d_BC[bc_side_idx(BC_side::ZMIN)],
                             cur->d_BC[bc_side_idx(BC_side::ZMAX)], cur->Dt_next, C_min, gamma, gamma_minus_one,
                             divgamma, K, cur->nb_x, cur->nb_y, cur->nb_z, DtDx, DtDy, DtDz, queue);
                queue.wait();
                T->total_compute  += fpga_hydro_compute;
                T->total_compute2 += sw_compute.stop();;
                // printf("[rank %d] done\n", rank);

                sw_device_swap.start();
                std::swap(cur->d_rhoE, cur->d_rhoE_next);
                std::swap(cur->d_uv  , cur->d_uv_next);
                std::swap(cur->d_wBx , cur->d_wBx_next);
                std::swap(cur->d_ByBz, cur->d_ByBz_next);
                queue.wait();
                T->dev_swap += sw_device_swap.stop();

                // Get back BCs data
                sw_device_to_host.start();
                for (size_t side = 0; side < cur->h_BC.size(); ++side) {
                    const auto bc_side = static_cast<BC_side>(side);
                    if (is_remote_boundary(cur->grid_i, cur->grid_j, cur->grid_k, bc_side)) {
                        size_t bytes = cur->bc_bytes(bc_side);
                        queue.memcpy(cur->h_BC[side].data(), cur->d_BC[side], bytes);
                    }
                    queue.wait();
                }
                T->device_to_host += sw_device_to_host.stop();

                // Get back new subdomain Dt & update min Dt
                DATATYPE Dt_local_temp;

                sw_dt_retrieval.start();
                queue.memcpy(&Dt_local_temp, cur->Dt_next, sizeof(DATATYPE)).wait();
                T->dt_retrieval += sw_dt_retrieval.stop();

                Dt_local_min = std::min(Dt_local_min, Dt_local_temp);
            }

            sw_mpi_barrier.start();
            MPI_Barrier(MPI_COMM_WORLD);
            T->mpi_barrier = sw_mpi_barrier.stop();

            sw_mpi_reduce.start();
            MPI_Allreduce(&Dt_local_min, &Dt_local, 1, MPI_DATATYPE, MPI_MIN, MPI_COMM_WORLD);
            T->mpi_reduce = sw_mpi_reduce.stop();
            // T->mpi_reduce = 0.0;

            if (!(Dt_local > 0.0) || !std::isfinite(Dt_local)) {
                if (rank == 0) fprintf(stderr, "FATAL: Invalid timestep (Dt=%.4e) at t=%.4e: rho <= 0, p <= 0 or NaN in the state. Simulation collapsed.\n", Dt_local, t_next);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }

            T->total_usage = sw_total_usage.stop();
            const int n_fields = sizeof(it_timers_t) / sizeof(double);

            struct { double val; int rank; } local_usg = { T->total_usage, rank }, global_usg;
            MPI_Allreduce(&local_usg, &global_usg, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);

            if (rank != 0 && rank == global_usg.rank) {
                MPI_Send(T, n_fields, MPI_DOUBLE, 0, 999, MPI_COMM_WORLD);
            } else if (rank == 0 && global_usg.rank != 0) {
                MPI_Recv(T, n_fields, MPI_DOUBLE, global_usg.rank, 999, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            // it_timers_t T_total;
            // MPI_Reduce(T, &T_total, sizeof(it_timers_t) / sizeof(double), MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            // if (rank == 0) *T = T_total;

            bool is_final_iteration = last_by_time || (it + 1 >= MAX_IT);
            if (rank == 0 && is_final_iteration) clock_gettime(CLOCK_MONOTONIC, &simu_t2);

            bool pull_data = (!disable_write && write_interval && ((it + 1) % write_interval == 0)) || is_final_iteration;
            if (pull_data) {
                for (auto *cur : local_sds) {
                    queue.memcpy(cur->h_rhoE.data(), cur->d_rhoE, cur->buffer_size_bytes_2vars);
                    queue.memcpy(cur->h_uv.data(), cur->d_uv, cur->buffer_size_bytes_2vars);
                    queue.memcpy(cur->h_wBx.data(), cur->d_wBx, cur->buffer_size_bytes_2vars);
                    queue.memcpy(cur->h_ByBz.data(), cur->d_ByBz, cur->buffer_size_bytes_2vars);
                    queue.wait();
                }
                MPI_Barrier(MPI_COMM_WORLD);
                // The div(B) check reads ghost cells that the kernel never writes. Their values (the neighbours'
                // planes of the new state) come with the next exchange: run it now, the next iteration skips it.
                it_timers_t T_check{};
                exchange_bc_separate(subdomains, it + 1, &T_check);
                bc_exchanged = true;
                for (auto *cur : local_sds) {
                    const size_t n[3] = {cur->nb_x, cur->nb_y, cur->nb_z};
                    for (size_t side = 0; side < 6; ++side) {
                        const auto bc_side = static_cast<BC_side>(side);
                        // Same-rank neighbour: the exchange swapped device pointers, its plane is in d_BC
                        if (!is_remote_boundary(cur->grid_i, cur->grid_j, cur->grid_k, bc_side))
                            queue.memcpy(cur->h_BC[side].data(), cur->d_BC[side], cur->bc_bytes(bc_side)).wait();
                        // Copy into the ghost layer the field differenced across this face: Bx, By or Bz
                        const size_t axis = side / 2, a1 = (axis == 0) ? 1 : 0, a2 = (axis == 2) ? 1 : 2;
                        size_t ijk[3];
                        ijk[axis] = (side % 2) ? n[axis] + ghost_size : 0;
                        for (size_t u = 0; u < n[a1]; ++u) for (size_t v = 0; v < n[a2]; ++v) {
                            ijk[a1] = u + ghost_size; ijk[a2] = v + ghost_size;
                            const size_t idx = ijk[0] * cur->zy_stride + ijk[1] * cur->z_stride + ijk[2];
                            const DATATYPE B = cur->h_BC[side][NBVAR * (u * n[a2] + v) + BX + axis];
                            if (axis == 0) cur->h_wBx[2*idx + 1] = B;
                            else if (axis == 1) cur->h_ByBz[2*idx] = B;
                            else cur->h_ByBz[2*idx + 1] = B;
                        }
                    }
                }
                ensure_mass_conservation(initial_mass, subdomains, it + 1, t_next);
                double current_mass_change = verify_state(initial_invariants, subdomains, it + 1, t_next, DX, DY, DZ);
                if (is_final_iteration) final_mass_change = current_mass_change;


                sw_io.start();
                if (!disable_write) write_results(subdomains, it + 1, t_next);
                T->file_io = sw_io.stop();
            }
            if (rank == 0) printf("[it=%4lu] hydro_fvm compute time t=%.4e (Dt=%.3e) : %.5f s (%.2f ms, %.0f us, %.0f us, %.0f us, %.2f ms)\n",
                    it + 1, t_next, Dt_step, T->total_usage / 1e6, T->host_to_device / 1e3, T->boundaries_y,
                    T->boundaries_x, T->total_compute, T->device_to_host / 1e3);


            ++it; t = t_next; final_it = is_final_iteration;
        }

        // --- CLEANUP ---
        // Explicitly clear subdomain pointers to free memory BEFORE queue destruction
        local_sds.clear();
        subdomains.clear();

    } // --- SCOPE END --- 
    // The FPGA context is released : 'queue' and 'device' objects are destroyed

    if (rank == 0) {
        double t_simu_sec = get_time_us(simu_t1, simu_t2) / 1e6;
        printf("Total execution time: %.3f s\n", t_simu_sec);

        // Statistics
        // Report II and bandwidth
        // Get frequency from executable file (using aocl info). If not found, assume it's 480MHz
        double frequency = 480e6;
        read_frequency(argv[0], &frequency);

        std::cout << "\n";
        stats_t res_host_to_device = print_stats(timers, &it_timers_t::host_to_device, "CPU→FPGA");
        stats_t res_device_to_host = print_stats(timers, &it_timers_t::device_to_host, "FPGA→CPU");
        stats_t res_total_usage    = print_stats(timers, &it_timers_t::total_usage, "TOTAL usage");
        stats_t res_total_compute  = print_stats(timers, &it_timers_t::total_compute, "TOTAL compute");
        stats_t res_boundaries_x   = print_stats(timers, &it_timers_t::boundaries_x, "boundaries X");
        stats_t res_boundaries_y   = print_stats(timers, &it_timers_t::boundaries_y, "boundaries Y");
        stats_t res_boundaries_z   = print_stats(timers, &it_timers_t::boundaries_z, "boundaries Z");
        stats_t res_mpi_exchange   = print_stats(timers, &it_timers_t::mpi_exchange, "MPI exchange");
        stats_t res_mpi_exchange1  = print_stats(timers, &it_timers_t::mpi_exchange1, "MPI exchange p.1/3");
        stats_t res_mpi_exchange2  = print_stats(timers, &it_timers_t::mpi_exchange2, "MPI exchange p.2/3");
        stats_t res_mpi_exchange3  = print_stats(timers, &it_timers_t::mpi_exchange3, "MPI exchange p.3/3");
        stats_t res_mpi_barrier    = print_stats(timers, &it_timers_t::mpi_barrier, "MPI Barrier");
        stats_t res_mpi_reduce     = print_stats(timers, &it_timers_t::mpi_reduce, "MPI reduce");
        stats_t res_dt_retrieval   = print_stats(timers, &it_timers_t::dt_retrieval, "Dt Retrieval");
        stats_t res_dev_swap       = print_stats(timers, &it_timers_t::dev_swap, "Device Swap");
        stats_t res_file_io        = print_stats(timers, &it_timers_t::file_io, "File I/O");

        printf("Total execution time: %.3f s\n", t_simu_sec);

        printf("\n=== Estimated II per kernel\n");
        printf("Assuming Design Frequency is %.2lf MHz\n", frequency / 1e6);

        const double problem_size = double(NB_X*NB_Y*NB_Z);
        // const unsigned long boundary_problem_size_x = 2*NB_Y*NB_Z;
        // const unsigned long boundary_problem_size_y = 2*NB_X*NB_Z;
        // const unsigned long boundary_problem_size_z = 2*NB_X*NB_Y;
        // printf("update_boundaries_x   ~ II = %.3lf\n", ii(res_boundaries_x.mean, frequency, double(boundary_problem_size_x)));
        // printf("update_boundaries_y   ~ II = %.3lf\n", ii(res_boundaries_y.mean, frequency, double(boundary_problem_size_y)));
        // printf("update_boundaries_z   ~ II = %.3lf\n", ii(res_boundaries_z.mean, frequency, double(boundary_problem_size_z)));
        printf("compute_hydro         ~ II = %.3lf\n", ii(res_total_compute.mean, frequency, problem_size));

        printf("TOTAL usage           ~ II = %.3lf\n", ii(res_total_usage.mean, frequency, problem_size));

        printf("\nTiming Breakdown\n");
        double pt = (1 / res_total_usage.mean) * 100;
        printf(" 100 %% (%.3lf s) per iteration\n", res_total_usage.mean / 1e6);
        printf(" %5.1lf %% (%.3lf s) Compute\n", res_total_compute.mean * pt, res_total_compute.mean / 1e6);

        double copies_total_s = res_host_to_device.mean + res_device_to_host.mean;
        printf(" %5.1lf %% (%.3lf s) Copies (%2.1lf %% CPU→FPGA + %2.1lf %% FPGA→CPU) (%.3lf s + %.3lf s)\n",
               copies_total_s * pt, copies_total_s / 1e6, res_host_to_device.mean * pt, res_device_to_host.mean * pt,
               res_host_to_device.mean / 1e6, res_device_to_host.mean / 1e6);

        double boundaries_total_s = res_boundaries_x.mean + res_boundaries_y.mean + res_boundaries_z.mean;
        printf(" %5.1lf %% (%.3lf s) Boundary Conditions (%2.1lf %% BC X + %2.1lf %% BC Y + %2.1lf %% BC Z) (%.3lf s + %.3lf s + %.3lf s)\n",
               boundaries_total_s * pt, boundaries_total_s / 1e6, res_boundaries_x.mean * pt,
               res_boundaries_y.mean * pt, res_boundaries_z.mean * pt, res_boundaries_x.mean / 1e6, res_boundaries_y.mean / 1e6, res_boundaries_z.mean / 1e6);

        double mpi_total_s = res_mpi_exchange.mean + res_mpi_reduce.mean;
        printf(" %5.1lf %% (%.3lf s) MPI Overheads (%2.1lf %% Exchange + %2.1lf %% Reduce) (%.3lf s + %.3lf s)\n",
               mpi_total_s * pt, mpi_total_s / 1e6, res_mpi_exchange.mean * pt, res_mpi_reduce.mean * pt, res_mpi_exchange.mean / 1e6, res_mpi_reduce.mean / 1e6);

        printf(" %5.1lf %% (%.3lf s) MPI Exchange breakdown (%2.1lf %% Exchange1 + %2.1lf %% Exchange2 + %2.1lf %% Exchange3) (%.3lf s + %.3lf s + %.3lf s)\n",
               res_mpi_exchange.mean * pt, res_mpi_exchange.mean / 1e6,
               res_mpi_exchange1.mean * pt, res_mpi_exchange2.mean * pt, res_mpi_exchange3.mean * pt,
               res_mpi_exchange1.mean / 1e6, res_mpi_exchange2.mean / 1e6, res_mpi_exchange3.mean / 1e6);

        printf(" %5.1lf %% (%.3lf s) MPI Barrier (after launcher) (%.3lf s)\n",
               res_mpi_barrier.mean * pt, res_mpi_barrier.mean / 1e6, res_mpi_barrier.mean / 1e6);

        printf(" %5.1lf %% (%.3lf s) Dt Retrieval\n", res_dt_retrieval.mean * pt, res_dt_retrieval.mean / 1e6);
        printf(" %5.1lf %% (%.3lf s) Device Swap\n", res_dev_swap.mean * pt, res_dev_swap.mean / 1e6);

        double tracked_total_s = res_total_compute.mean + res_host_to_device.mean + res_device_to_host.mean +
                                 res_boundaries_x.mean + res_boundaries_y.mean + res_boundaries_z.mean + res_mpi_barrier.mean +
                                 res_mpi_exchange.mean + res_mpi_reduce.mean + res_dt_retrieval.mean +
                                 res_dev_swap.mean;
        double untracked_s = res_total_usage.mean - tracked_total_s;
        printf(" %5.1lf %% (%.3lf s) Host/Driver Overhead\n", untracked_s * pt, untracked_s / 1e6);

        printf("   ---   (%.3lf s) File I/O [Excluded from iteration %%]\n", res_file_io.mean / 1e6);

        printf("\n");
        printf("Subdomains : [%lu][%lu][%lu] = %lu\n", NB_SUBDOMAINS_X, NB_SUBDOMAINS_Y, NB_SUBDOMAINS_Z, NB_SUBDOMAINS_X * NB_SUBDOMAINS_Y * NB_SUBDOMAINS_Z);
        printf("Problem size : %.2e\n", problem_size);
        printf("FPGA RAM usage : %.2f GB (%.1f %%)\n", needed_mem_gb, double(needed_mem_gb / global_mem_gb * 100));
        printf("CACHE_SIZE usage : %ld (%.1f %%)\n", needed_cache_size, double(needed_cache_size) / double(CACHE_SIZE) * 100);
        printf("Mass change : %.2e\n", final_mass_change);

        const double total_bytes = arrays_count * problem_size * sizeof(DATATYPE);
        const size_t zy_stride = (NB_Y + 2*ghost_size) * (NB_Z + 2*ghost_size);
        const size_t zy_stride_bytes = NBVAR * zy_stride * sizeof(DATATYPE);

        printf("Estimated Throughput : %.3f GB/s (all code)\n", throughput(total_bytes, res_total_usage.mean));
        printf("Estimated Throughput : %.3f GB/s (FPGA compute)\n", throughput(total_bytes, res_total_compute.mean));
        printf("Estimated Throughput : %.3f GB/s (CPU to FPGA)\n", throughput(zy_stride_bytes, res_host_to_device.mean));
        printf("Estimated Throughput : %.3f GB/s (FPGA to CPU)\n", throughput(zy_stride_bytes, res_device_to_host.mean));

        printf("Performance : %.3f Mc/s (all code)\n", performance(problem_size, res_total_usage.mean));
        printf("Performance : %.3f Mc/s (FPGA compute)\n", performance(problem_size, res_total_compute.mean));
    }

    MPI_Finalize();

    return 0;
}
