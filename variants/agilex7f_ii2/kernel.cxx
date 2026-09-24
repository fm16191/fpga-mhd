#include "kernel.hpp"

constexpr size_t ghost_size = 1;

// Helper to convert Conservative (U) to Primitive (Q) variables for MHD
static inline void core_math_primitive(const DATATYPE U_rho, const DATATYPE U_mx, const DATATYPE U_my,
                                       const DATATYPE U_mz, const DATATYPE U_E, const DATATYPE U_Bx,
                                       const DATATYPE U_By, const DATATYPE U_Bz, const DATATYPE gamma_minus_one,
                                       DATATYPE &Q_rho, DATATYPE &inv_Q_rho, DATATYPE &Q_ux, DATATYPE &Q_uy,
                                       DATATYPE &Q_uz, DATATYPE &Q_p, DATATYPE &Q_Bx, DATATYPE &Q_By,
                                       DATATYPE &Q_Bz, DATATYPE &Bnorm2)
{
    // Primitive variables
    Q_rho = U_rho;
    inv_Q_rho = ONE / Q_rho;
    Q_ux = U_mx * inv_Q_rho;
    Q_uy = U_my * inv_Q_rho;
    Q_uz = U_mz * inv_Q_rho;

    Q_Bx = U_Bx;
    Q_By = U_By;
    Q_Bz = U_Bz;

    Bnorm2 = Q_Bx*Q_Bx + Q_By*Q_By + Q_Bz*Q_Bz;
    FPGA_REGISTER const DATATYPE v2 = Q_ux*Q_ux + Q_uy*Q_uy + Q_uz*Q_uz;
    
    Q_p = gamma_minus_one * (U_E - HALF * (U_rho * v2 + Bnorm2)); 
}

static inline void ca_co_computations(const DATATYPE gamma, const DATATYPE Q_p, const DATATYPE inv_Q_rho,
                                      const DATATYPE Bnorm2, DATATYPE &c02, DATATYPE &ca2)
{
    c02 = gamma * Q_p * inv_Q_rho;
    ca2 = Bnorm2 * inv_Q_rho;
}

/*** Finite Volume Method (FVM) kernel for MHD
 * Computes flux between the left and right cells.
 */
static void compute_fluxes(const DATATYPE Q_rho_from, const DATATYPE inv_Q_rho_from, const DATATYPE Q_ux_from,
                           const DATATYPE Q_uy_from, const DATATYPE Q_uz_from, const DATATYPE Q_p_from,
                           const DATATYPE Q_Bx_from, const DATATYPE Q_By_from, const DATATYPE Q_Bz_from,
                           const DATATYPE Bnorm2_from, const DATATYPE c02_from, const DATATYPE ca2_from,
                           const DATATYPE Q_rho_to, const DATATYPE inv_Q_rho_to, const DATATYPE Q_ux_to,
                           const DATATYPE Q_uy_to, const DATATYPE Q_uz_to, const DATATYPE Q_p_to,
                           const DATATYPE Q_Bx_to, const DATATYPE Q_By_to, const DATATYPE Q_Bz_to,
                           const DATATYPE Bnorm2_to, const DATATYPE c02_to, const DATATYPE ca2_to,
                           const DATATYPE K, const DATATYPE divgamma,
                           DATATYPE &F_for_rho, DATATYPE &F_for_ux, DATATYPE &F_for_uy, DATATYPE &F_for_uz,
                           DATATYPE &F_for_E, DATATYPE &F_for_Bx, DATATYPE &F_for_By, DATATYPE &F_for_Bz)
{
    FPGA_REGISTER DATATYPE Q_upwind_rho, Q_upwind_ux, Q_upwind_uy, Q_upwind_uz, Q_upwind_p, Q_upwind_Bx, Q_upwind_By, Q_upwind_Bz;
    FPGA_REGISTER DATATYPE U_upwind_rho, U_upwind_ux, U_upwind_uy, U_upwind_uz, U_upwind_p, U_upwind_Bx, U_upwind_By, U_upwind_Bz;
    FPGA_REGISTER DATATYPE Q_upwind_Bnorm;

    // Left variables
    const DATATYPE cap2_from = Q_Bx_from * Q_Bx_from * inv_Q_rho_from;
    const DATATYPE temp_c02_plus_ca2_from = c02_from + ca2_from;
    const DATATYPE cf_from = SQRT(HALF * temp_c02_plus_ca2_from + HALF * SQRT(temp_c02_plus_ca2_from * temp_c02_plus_ca2_from - FOUR * c02_from*cap2_from));
    const DATATYPE cl_from = Q_rho_from * cf_from;
    const DATATYPE emag_from = HALF * Bnorm2_from;

    // Right variables
    const DATATYPE cap2_to = Q_Bx_to*Q_Bx_to * inv_Q_rho_to;
    const DATATYPE temp_c02_plus_ca2_to = c02_to + ca2_to;
    const DATATYPE cf_to = SQRT(HALF * temp_c02_plus_ca2_to + HALF * SQRT(temp_c02_plus_ca2_to * temp_c02_plus_ca2_to - FOUR * c02_to*cap2_to));
    const DATATYPE cl_to = Q_rho_to * cf_to;
    const DATATYPE emag_to = HALF * Bnorm2_to;

    const DATATYPE a = K * MMAX(cl_from, cl_to);
    const DATATYPE diva = ONE / a;

    FPGA_REGISTER DATATYPE Q_pp_from[3], Q_pp_to[3];
    Q_pp_from[0] = - Q_Bx_from * Q_Bx_from + Q_p_from + emag_from;
    Q_pp_from[1] = - Q_Bx_from * Q_By_from;
    Q_pp_from[2] = - Q_Bx_from * Q_Bz_from;

    Q_pp_to[0] = - Q_Bx_to * Q_Bx_to + Q_p_to + emag_to;
    Q_pp_to[1] = - Q_Bx_to * Q_By_to;
    Q_pp_to[2] = - Q_Bx_to * Q_Bz_to;

    FPGA_REGISTER DATATYPE Q_u_star[3], Q_p_star[3];

    Q_u_star[0] = HALF * ((Q_ux_from + Q_ux_to) - diva * (Q_pp_to[0] - Q_pp_from[0]));
    Q_u_star[1] = HALF * ((Q_uy_from + Q_uy_to) - diva * (Q_pp_to[1] - Q_pp_from[1]));
    Q_u_star[2] = HALF * ((Q_uz_from + Q_uz_to) - diva * (Q_pp_to[2] - Q_pp_from[2]));
    Q_p_star[0] = HALF * ((Q_pp_to[0] + Q_pp_from[0]) - a * (Q_ux_to - Q_ux_from));
    Q_p_star[1] = HALF * ((Q_pp_to[1] + Q_pp_from[1]) - a * (Q_uy_to - Q_uy_from));
    Q_p_star[2] = HALF * ((Q_pp_to[2] + Q_pp_from[2]) - a * (Q_uz_to - Q_uz_from));

    const bool up_ustar = Q_u_star[0] > ZERO;
    Q_upwind_rho = up_ustar ? Q_rho_from : Q_rho_to;
    Q_upwind_ux  = up_ustar ? Q_ux_from : Q_ux_to;
    Q_upwind_uy  = up_ustar ? Q_uy_from : Q_uy_to;
    Q_upwind_uz  = up_ustar ? Q_uz_from : Q_uz_to;
    Q_upwind_p   = up_ustar ? Q_p_from : Q_p_to;

    // DATATYPE B_next = up_ustar ? Q_Bx_from : Q_Bx_to;
    DATATYPE B_down = (Q_u_star[0] < ZERO) ? Q_Bx_from : Q_Bx_to;
    Q_upwind_Bx     = up_ustar ? Q_Bx_from : Q_Bx_to;
    Q_upwind_By     = up_ustar ? Q_By_from : Q_By_to;
    Q_upwind_Bz     = up_ustar ? Q_Bz_from : Q_Bz_to;
    Q_upwind_Bnorm  = up_ustar ? Bnorm2_from : Bnorm2_to;

    // Compute back the conservative variables
    U_upwind_rho = Q_upwind_rho;
    U_upwind_ux  = Q_upwind_ux * Q_upwind_rho;
    U_upwind_uy  = Q_upwind_uy * Q_upwind_rho;
    U_upwind_uz  = Q_upwind_uz * Q_upwind_rho;

    DATATYPE eint = Q_upwind_p * divgamma;
    DATATYPE ekin = HALF * Q_upwind_rho * (Q_upwind_ux*Q_upwind_ux + Q_upwind_uy*Q_upwind_uy + Q_upwind_uz*Q_upwind_uz);
    DATATYPE emag = HALF * (Q_upwind_Bnorm);

    U_upwind_p = eint + ekin + emag;
    U_upwind_Bx = Q_upwind_Bx;
    U_upwind_By = Q_upwind_By;
    U_upwind_Bz = Q_upwind_Bz;

    // Compute fluxes
    F_for_rho = U_upwind_rho * Q_u_star[0] + ZERO;
    F_for_ux  = U_upwind_ux  * Q_u_star[0] + Q_p_star[0];
    F_for_uy  = U_upwind_uy  * Q_u_star[0] + Q_p_star[1];
    F_for_uz  = U_upwind_uz  * Q_u_star[0] + Q_p_star[2];
    F_for_E   = U_upwind_p   * Q_u_star[0] + (Q_p_star[0]*Q_u_star[0] + Q_p_star[1]*Q_u_star[1] + Q_p_star[2]*Q_u_star[2]);

    F_for_Bx  = U_upwind_Bx  * Q_u_star[0] - B_down * Q_u_star[0];
    F_for_By  = U_upwind_By  * Q_u_star[0] - B_down * Q_u_star[1];
    F_for_Bz  = U_upwind_Bz  * Q_u_star[0] - B_down * Q_u_star[2];
}

/*** Finite Volume Method (FVM) kernel for MHD
 * Optimized with Flux Reuse and Forwarding (8 Variables)
 */
static void kernel_mh3d_fvm(const DATATYPE *__restrict__ d_rhoE, const DATATYPE *__restrict__ d_uv,
                            const DATATYPE *__restrict__ d_wBx, const DATATYPE *__restrict__ d_ByBz,
                            DATATYPE *__restrict__ d_rhoE_next, DATATYPE *__restrict__ d_uv_next,
                            DATATYPE *__restrict__ d_wBx_next, DATATYPE *__restrict__ d_ByBz_next,
                            DATATYPE *__restrict__ d_BC_xmin, DATATYPE *__restrict__ d_BC_xmax,
                            DATATYPE *__restrict__ d_BC_ymin, DATATYPE *__restrict__ d_BC_ymax,
                            DATATYPE *__restrict__ d_BC_zmin, DATATYPE *__restrict__ d_BC_zmax,
                            const DATATYPE K, const DATATYPE gamma, const DATATYPE gamma_minus_one,
                            const DATATYPE divgamma, const NB_AC_TYPE local_NB_X, const NB_AC_TYPE local_NB_Y,
                            const NB_AC_TYPE local_NB_Z, const DATATYPE DtDx, const DATATYPE DtDy,
                            const DATATYPE DtDz, const DATATYPE C_min, DATATYPE *__restrict Dt_next)
{
    const NB_AC_TYPE x_stride = local_NB_X + 2;
    const NB_AC_TYPE y_stride = local_NB_Y + 2;
    const NB_AC_TYPE z_stride = local_NB_Z + 2;
    const idx_AC_TYPE zy_stride = idx_AC_TYPE(y_stride * z_stride);
    const idx_AC_TYPE max = idx_AC_TYPE(x_stride * y_stride * z_stride);

    // --- BUFFERS (8 Variables) ---
    // SPLIT CACHE: 1 Read / 1 Write per buffer to avoid duplication
    
    // Cache A: Input Stage
    // Size: CACHE_SIZE_Z (Small, covers z_stride)
    DATATYPE cache_A_rho[CACHE_SIZE_Z];
    DATATYPE cache_A_E  [CACHE_SIZE_Z];
    DATATYPE cache_A_mx [CACHE_SIZE_Z];
    DATATYPE cache_A_my [CACHE_SIZE_Z];
    DATATYPE cache_A_mz [CACHE_SIZE_Z];
    DATATYPE cache_A_Bx [CACHE_SIZE_Z];
    DATATYPE cache_A_By [CACHE_SIZE_Z];
    DATATYPE cache_A_Bz [CACHE_SIZE_Z];

    // Cache B: Pipeline Stage
    // Write: Top Neighbor (l - z_stride) [from Cache A]
    // Read:  Left Neighbor (l - zy_stride) [relative to current l] -> Passes to Flux X
    DATATYPE cache_B_rho[CACHE_SIZE];
    DATATYPE cache_B_E  [CACHE_SIZE];
    DATATYPE cache_B_mx [CACHE_SIZE];
    DATATYPE cache_B_my [CACHE_SIZE];
    DATATYPE cache_B_mz [CACHE_SIZE];
    DATATYPE cache_B_Bx [CACHE_SIZE];
    DATATYPE cache_B_By [CACHE_SIZE];
    DATATYPE cache_B_Bz [CACHE_SIZE];

    // 2. Temp Buffer Z (Partial sum resolved in Z)
    // CACHE_SIZE_Z as it covers dependency up to l-1 and z-stride range interactions)
    DATATYPE temp_z_rho[CACHE_SIZE_Z];
    DATATYPE temp_z_E  [CACHE_SIZE_Z];
    DATATYPE temp_z_mx [CACHE_SIZE_Z];
    DATATYPE temp_z_my [CACHE_SIZE_Z];
    DATATYPE temp_z_mz [CACHE_SIZE_Z];
    DATATYPE temp_z_Bx [CACHE_SIZE_Z];
    DATATYPE temp_z_By [CACHE_SIZE_Z];
    DATATYPE temp_z_Bz [CACHE_SIZE_Z];

    // 3. Temp Buffer Y (Partial sum resolved in Y)
    DATATYPE temp_y_rho[CACHE_SIZE];
    DATATYPE temp_y_E  [CACHE_SIZE];
    DATATYPE temp_y_mx [CACHE_SIZE];
    DATATYPE temp_y_my [CACHE_SIZE];
    DATATYPE temp_y_mz [CACHE_SIZE];
    DATATYPE temp_y_Bx [CACHE_SIZE];
    DATATYPE temp_y_By [CACHE_SIZE];
    DATATYPE temp_y_Bz [CACHE_SIZE];

    DATATYPE max_speed = ZERO;

    // --- REGISTERS ---
    // Accumulator for U_curr + InFluxes
    FPGA_REGISTER DATATYPE reg_prev_rho = ZERO;
    FPGA_REGISTER DATATYPE reg_prev_E   = ZERO;
    FPGA_REGISTER DATATYPE reg_prev_mx  = ZERO;
    FPGA_REGISTER DATATYPE reg_prev_my  = ZERO;
    FPGA_REGISTER DATATYPE reg_prev_mz  = ZERO;
    FPGA_REGISTER DATATYPE reg_prev_Bx  = ZERO;
    FPGA_REGISTER DATATYPE reg_prev_By  = ZERO;
    FPGA_REGISTER DATATYPE reg_prev_Bz  = ZERO;

    // --- REGISTERS for Z-Neighbor Forwarding ---
    FPGA_REGISTER DATATYPE reg_last_U_rho = ZERO;
    FPGA_REGISTER DATATYPE reg_last_U_E   = ZERO;
    FPGA_REGISTER DATATYPE reg_last_U_mx  = ZERO;
    FPGA_REGISTER DATATYPE reg_last_U_my  = ZERO;
    FPGA_REGISTER DATATYPE reg_last_U_mz  = ZERO;
    FPGA_REGISTER DATATYPE reg_last_U_Bx  = ZERO;
    FPGA_REGISTER DATATYPE reg_last_U_By  = ZERO;
    FPGA_REGISTER DATATYPE reg_last_U_Bz  = ZERO;

    // --- 1. Indices & Masks ---
    size_t row_pos = 0;
    size_t col_pos = 0;
    size_t dep_pos = 0;

    FPGA_IVDEP [[intel::initiation_interval(2)]]
    for (idx_AC_TYPE l = 1; l < max - 1; ++l) {
        // row_pos, col_pos, dep_pos are now counters. They should be computed at end of loop,
        // but because we are starting at dep_col = 0 and l=1, we are good.

        // --- Update Indices for NEXT iteration (End of Loop) ---
        size_t next_dep = dep_pos + 1;
        bool z_overflow = (next_dep == z_stride);
        dep_pos = z_overflow ? 0 : next_dep;

        if (z_overflow) {
            size_t next_col = col_pos + 1;
            bool y_overflow = (next_col == y_stride);
            col_pos = y_overflow ? 0 : next_col;

            if (y_overflow) row_pos++;
        }

        const idx_AC_TYPE mask_Z = (CACHE_SIZE_Z - 1);
        const idx_AC_TYPE cache_idx_curr_Z   = l & mask_Z;
        const idx_AC_TYPE cache_idx_prev_z_Z = (l - 1) & mask_Z;
        const idx_AC_TYPE cache_idx_prev_y_Z = (l - z_stride) & mask_Z;

        const idx_AC_TYPE cache_idx_curr   = l & (CACHE_SIZE - 1);
        // const idx_AC_TYPE cache_idx_prev_z = (l - 1) & (CACHE_SIZE - 1); // REMOVED: Replaced by register forwarding
        const idx_AC_TYPE cache_idx_prev_y = (l - z_stride) & (CACHE_SIZE - 1);
        const idx_AC_TYPE cache_idx_prev_x = (l - zy_stride) & (CACHE_SIZE - 1);

        // Masks to replace continue
        // We can compute fluxes if neighbors are within valid range (past ghost cells)
        bool is_computable  = (row_pos >= ghost_size && col_pos >= ghost_size && dep_pos >= ghost_size);

        // Writing Masks
        // const bool write_z_valid = dep_pos >= ghost_size + 1 && valid_range_x && valid_range_y;
        // const bool write_y_valid = col_pos >= ghost_size + 1 && valid_range_x && valid_range_z;
        bool flux_y_valid   = (col_pos >= ghost_size); // Flux from Top neighbor
        bool flux_z_valid   = (dep_pos >= ghost_size); // Flux from Back neighbor

        // Strict Masks (Physical Domain Checks)
        bool valid_range_x = (row_pos >= ghost_size && row_pos < local_NB_X + ghost_size);
        bool valid_range_y = (col_pos >= ghost_size && col_pos < local_NB_Y + ghost_size);
        bool valid_range_z = (dep_pos >= ghost_size && dep_pos < local_NB_Z + ghost_size);

        // Finalize Validity: Can we write back the fully updated cell?
        // We write back cell at (l - zy_stride), which corresponds to (row-1).
        // Must ensure row-1 is a valid physical cell index.
        bool finalize_valid = (row_pos >= ghost_size + 1 && valid_range_y && valid_range_z);

        // --- Boundary Condition Masks ---
        bool is_curr_xmax_wall = (row_pos == local_NB_X + ghost_size) && valid_range_y && valid_range_z;
        bool is_curr_ymax_wall = (col_pos == local_NB_Y + ghost_size) && valid_range_x && valid_range_z;
        bool is_curr_zmax_wall = (dep_pos == local_NB_Z + ghost_size) && valid_range_x && valid_range_y;

        // --- 2. Load Current Cell ---
        DATATYPE U_rho_curr, U_E_curr, U_mx_curr, U_my_curr, U_mz_curr, U_Bx_curr, U_By_curr, U_Bz_curr;
        DATATYPE Q_rho_curr, Q_ux_curr, Q_uy_curr, Q_uz_curr, Q_p_curr, Q_Bx_curr, Q_By_curr, Q_Bz_curr;
        DATATYPE inv_Q_rho_curr, Bnorm2_curr, c02_curr, ca2_curr;

        U_rho_curr = d_rhoE  [2*l];
        U_E_curr   = d_rhoE  [2*l+1];
        U_mx_curr  = d_uv    [2*l];
        U_my_curr  = d_uv    [2*l+1];
        U_mz_curr  = d_wBx   [2*l];
        U_Bx_curr  = d_wBx   [2*l+1];
        U_By_curr  = d_ByBz  [2*l];
        U_Bz_curr  = d_ByBz  [2*l+1];

        // Boundary Loading if current cell is on a computed wall
        DATATYPE raw_rho, raw_mx, raw_my, raw_mz, raw_E, raw_Bx, raw_By, raw_Bz;
        if (is_curr_xmax_wall) {
            // const size_t bc_idx = NBVAR * ((col_pos - ghost_size) * local_NB_Z + (dep_pos - ghost_size));
            // raw_rho = d_BC_xmax[bc_idx + ID];
            // raw_mx  = d_BC_xmax[bc_idx + IU];
            // raw_my  = d_BC_xmax[bc_idx + IV];
            // raw_mz  = d_BC_xmax[bc_idx + IW];
            // raw_E   = d_BC_xmax[bc_idx + IP];
            // raw_Bx  = d_BC_xmax[bc_idx + BX];
            // raw_By  = d_BC_xmax[bc_idx + BY];
            // raw_Bz  = d_BC_xmax[bc_idx + BZ];
            
            const size_t bc_idx_vec = ((col_pos - ghost_size) * local_NB_Z + (dep_pos - ghost_size));
            StateBlock wall_data = reinterpret_cast<const StateBlock*>(d_BC_xmax)[bc_idx_vec];

            raw_rho = wall_data[ID];
            raw_mx  = wall_data[IU];
            raw_my  = wall_data[IV];
            raw_mz  = wall_data[IW];
            raw_E   = wall_data[IP];
            raw_Bx  = wall_data[BX];
            raw_By  = wall_data[BY];
            raw_Bz  = wall_data[BZ];
        }
        if (is_curr_ymax_wall) {
            // const size_t bc_idx = NBVAR * ((row_pos - ghost_size) * local_NB_Z + (dep_pos - ghost_size));
            // raw_rho = d_BC_ymax[bc_idx + ID];
            // raw_mx  = d_BC_ymax[bc_idx + IU];
            // raw_my  = d_BC_ymax[bc_idx + IV];
            // raw_mz  = d_BC_ymax[bc_idx + IW];
            // raw_E   = d_BC_ymax[bc_idx + IP];
            // raw_Bx  = d_BC_ymax[bc_idx + BX];
            // raw_By  = d_BC_ymax[bc_idx + BY];
            // raw_Bz  = d_BC_ymax[bc_idx + BZ];
            const size_t bc_idx_vec = ((row_pos - ghost_size) * local_NB_Z + (dep_pos - ghost_size));
            StateBlock wall_data = reinterpret_cast<const StateBlock*>(d_BC_ymax)[bc_idx_vec];

            raw_rho = wall_data[ID];
            raw_mx  = wall_data[IU];
            raw_my  = wall_data[IV];
            raw_mz  = wall_data[IW];
            raw_E   = wall_data[IP];
            raw_Bx  = wall_data[BX];
            raw_By  = wall_data[BY];
            raw_Bz  = wall_data[BZ];
        }
        if (is_curr_zmax_wall) {
            // const size_t bc_idx = NBVAR * ((row_pos - ghost_size) * local_NB_Y + (col_pos - ghost_size));
            // raw_rho = d_BC_zmax[bc_idx + ID];
            // raw_mx  = d_BC_zmax[bc_idx + IU];
            // raw_my  = d_BC_zmax[bc_idx + IV];
            // raw_mz  = d_BC_zmax[bc_idx + IW];
            // raw_E   = d_BC_zmax[bc_idx + IP];
            // raw_Bx  = d_BC_zmax[bc_idx + BX];
            // raw_By  = d_BC_zmax[bc_idx + BY];
            // raw_Bz  = d_BC_zmax[bc_idx + BZ];
            const size_t bc_idx_vec = ((row_pos - ghost_size) * local_NB_Y + (col_pos - ghost_size));
            StateBlock wall_data = reinterpret_cast<const StateBlock*>(d_BC_zmax)[bc_idx_vec];

            raw_rho = wall_data[ID];
            raw_mx  = wall_data[IU];
            raw_my  = wall_data[IV];
            raw_mz  = wall_data[IW];
            raw_E   = wall_data[IP];
            raw_Bx  = wall_data[BX];
            raw_By  = wall_data[BY];
            raw_Bz  = wall_data[BZ];
        }

        bool is_wall = is_curr_xmax_wall || is_curr_ymax_wall || is_curr_zmax_wall;
        U_rho_curr = (is_wall ? raw_rho : U_rho_curr);
        U_mx_curr  = (is_wall ? raw_mx  : U_mx_curr);
        U_my_curr  = (is_wall ? raw_my  : U_my_curr);
        U_mz_curr  = (is_wall ? raw_mz  : U_mz_curr);
        U_E_curr   = (is_wall ? raw_E   : U_E_curr);
        U_Bx_curr  = (is_wall ? raw_Bx  : U_Bx_curr);
        U_By_curr  = (is_wall ? raw_By  : U_By_curr);
        U_Bz_curr  = (is_wall ? raw_Bz  : U_Bz_curr);

        // if(is_wall) {
        //     U_rho_curr = raw_rho; U_mx_curr = raw_mx; U_my_curr = raw_my; U_mz_curr = raw_mz;
        //     U_E_curr = raw_E; U_Bx_curr = raw_Bx; U_By_curr = raw_By; U_Bz_curr = raw_Bz;
        // }

        core_math_primitive(U_rho_curr, U_mx_curr, U_my_curr, U_mz_curr, U_E_curr, U_Bx_curr, U_By_curr, U_Bz_curr,
                            gamma_minus_one, Q_rho_curr, inv_Q_rho_curr, Q_ux_curr, Q_uy_curr, Q_uz_curr, Q_p_curr,
                            Q_Bx_curr, Q_By_curr, Q_Bz_curr, Bnorm2_curr);
        ca_co_computations(gamma, Q_p_curr, inv_Q_rho_curr, Bnorm2_curr, c02_curr, ca2_curr);


        // --- CACHE PIPELINE (1 Read / 1 Write enforced) ---
        // 1. Write current input to Cache A
        cache_A_rho[cache_idx_curr_Z] = U_rho_curr;
        cache_A_E  [cache_idx_curr_Z] = U_E_curr;
        cache_A_mx [cache_idx_curr_Z] = U_mx_curr;
        cache_A_my [cache_idx_curr_Z] = U_my_curr;
        cache_A_mz [cache_idx_curr_Z] = U_mz_curr;
        cache_A_Bx [cache_idx_curr_Z] = U_Bx_curr;
        cache_A_By [cache_idx_curr_Z] = U_By_curr;
        cache_A_Bz [cache_idx_curr_Z] = U_Bz_curr;

        // 2. Read from Cache A (Top Neighbor: l - z_stride)
        DATATYPE pipe_U_rho_ymin = cache_A_rho[cache_idx_prev_y_Z];
        DATATYPE pipe_U_E_ymin   = cache_A_E  [cache_idx_prev_y_Z];
        DATATYPE pipe_U_mx_ymin  = cache_A_mx [cache_idx_prev_y_Z];
        DATATYPE pipe_U_my_ymin  = cache_A_my [cache_idx_prev_y_Z];
        DATATYPE pipe_U_mz_ymin  = cache_A_mz [cache_idx_prev_y_Z];
        DATATYPE pipe_U_Bx_ymin  = cache_A_Bx [cache_idx_prev_y_Z];
        DATATYPE pipe_U_By_ymin  = cache_A_By [cache_idx_prev_y_Z];
        DATATYPE pipe_U_Bz_ymin  = cache_A_Bz [cache_idx_prev_y_Z];

        // 3. Write Cache A output to Cache B
        // We write the "Top" value into the B buffer at the index corresponding to (l - z_stride)
        cache_B_rho[cache_idx_prev_y] = pipe_U_rho_ymin;
        cache_B_E  [cache_idx_prev_y] = pipe_U_E_ymin;
        cache_B_mx [cache_idx_prev_y] = pipe_U_mx_ymin;
        cache_B_my [cache_idx_prev_y] = pipe_U_my_ymin;
        cache_B_mz [cache_idx_prev_y] = pipe_U_mz_ymin;
        cache_B_Bx [cache_idx_prev_y] = pipe_U_Bx_ymin;
        cache_B_By [cache_idx_prev_y] = pipe_U_By_ymin;
        cache_B_Bz [cache_idx_prev_y] = pipe_U_Bz_ymin;

        // 4. Read from Cache B (Left Neighbor: l - zy_stride)
        // Accessing B at cache_idx_prev_x retrieves the value stored (zy_stride - z_stride) cycles ago.
        DATATYPE pipe_U_rho_xmin = cache_B_rho[cache_idx_prev_x];
        DATATYPE pipe_U_E_xmin   = cache_B_E  [cache_idx_prev_x];
        DATATYPE pipe_U_mx_xmin  = cache_B_mx [cache_idx_prev_x];
        DATATYPE pipe_U_my_xmin  = cache_B_my [cache_idx_prev_x];
        DATATYPE pipe_U_mz_xmin  = cache_B_mz [cache_idx_prev_x];
        DATATYPE pipe_U_Bx_xmin  = cache_B_Bx [cache_idx_prev_x];
        DATATYPE pipe_U_By_xmin  = cache_B_By [cache_idx_prev_x];
        DATATYPE pipe_U_Bz_xmin  = cache_B_Bz [cache_idx_prev_x];


        // --- 3. Flux Calculations (In-Fluxes to Current) ---
        DATATYPE fx_rho = ZERO, fx_mx = ZERO, fx_my = ZERO, fx_mz = ZERO, fx_E = ZERO, fx_Bx = ZERO, fx_By = ZERO, fx_Bz = ZERO;
        DATATYPE fy_rho = ZERO, fy_mx = ZERO, fy_my = ZERO, fy_mz = ZERO, fy_E = ZERO, fy_Bx = ZERO, fy_By = ZERO, fy_Bz = ZERO;
        DATATYPE fz_rho = ZERO, fz_mx = ZERO, fz_my = ZERO, fz_mz = ZERO, fz_E = ZERO, fz_Bx = ZERO, fz_By = ZERO, fz_Bz = ZERO;

        // A. Flux Z: Back Neighbor (now using Cache) -> Current (Q_curr)
        if (dep_pos >= ghost_size && valid_range_x && valid_range_y) {

            DATATYPE Q_rho_zmin, inv_Q_rho_zmin, Q_ux_zmin, Q_uy_zmin, Q_uz_zmin, Q_p_zmin;
            DATATYPE Q_Bx_zmin, Q_By_zmin, Q_Bz_zmin, Bnorm2_zmin;

            // USE THE FORWARDED VALUES HERE !
            core_math_primitive(reg_last_U_rho, reg_last_U_mx, reg_last_U_my, reg_last_U_mz, reg_last_U_E,
                                reg_last_U_Bx, reg_last_U_By, reg_last_U_Bz, gamma_minus_one, Q_rho_zmin,
                                inv_Q_rho_zmin, Q_ux_zmin, Q_uy_zmin, Q_uz_zmin, Q_p_zmin, Q_Bx_zmin, Q_By_zmin,
                                Q_Bz_zmin, Bnorm2_zmin);

            if (dep_pos == ghost_size) { // Back Wall
                // const size_t bc_idx = NBVAR * ((row_pos - ghost_size) * local_NB_Y + (col_pos - ghost_size));
                // DATATYPE U_rho_zmin = d_BC_zmin[bc_idx + ID];
                // DATATYPE U_mx_zmin  = d_BC_zmin[bc_idx + IU];
                // DATATYPE U_my_zmin  = d_BC_zmin[bc_idx + IV];
                // DATATYPE U_mz_zmin  = d_BC_zmin[bc_idx + IW];
                // DATATYPE U_E_zmin   = d_BC_zmin[bc_idx + IP];
                // DATATYPE U_Bx_zmin  = d_BC_zmin[bc_idx + BX];
                // DATATYPE U_By_zmin  = d_BC_zmin[bc_idx + BY];
                // DATATYPE U_Bz_zmin  = d_BC_zmin[bc_idx + BZ];
                const size_t bc_idx_vec = ((row_pos - ghost_size) * local_NB_Y + (col_pos - ghost_size));
                StateBlock wall_data = reinterpret_cast<const StateBlock*>(d_BC_zmin)[bc_idx_vec];

                DATATYPE U_rho_zmin = wall_data[ID];
                DATATYPE U_mx_zmin  = wall_data[IU];
                DATATYPE U_my_zmin  = wall_data[IV];
                DATATYPE U_mz_zmin  = wall_data[IW];
                DATATYPE U_E_zmin   = wall_data[IP];
                DATATYPE U_Bx_zmin  = wall_data[BX];
                DATATYPE U_By_zmin  = wall_data[BY];
                DATATYPE U_Bz_zmin  = wall_data[BZ];
                core_math_primitive(U_rho_zmin, U_mx_zmin, U_my_zmin, U_mz_zmin, U_E_zmin, U_Bx_zmin, U_By_zmin,
                                    U_Bz_zmin, gamma_minus_one, Q_rho_zmin, inv_Q_rho_zmin, Q_ux_zmin, Q_uy_zmin,
                                    Q_uz_zmin, Q_p_zmin, Q_Bx_zmin, Q_By_zmin, Q_Bz_zmin, Bnorm2_zmin);
            }

            DATATYPE c02_zmin, ca2_zmin;
            ca_co_computations(gamma, Q_p_zmin, inv_Q_rho_zmin, Bnorm2_zmin, c02_zmin, ca2_zmin);

            // Flux Z: Swap UX/UZ, BX/BZ
            compute_fluxes(Q_rho_zmin, inv_Q_rho_zmin, Q_uz_zmin, Q_uy_zmin, Q_ux_zmin, Q_p_zmin, Q_Bz_zmin, Q_By_zmin, Q_Bx_zmin,
                           Bnorm2_zmin, c02_zmin, ca2_zmin, Q_rho_curr, inv_Q_rho_curr, Q_uz_curr, Q_uy_curr, Q_ux_curr, Q_p_curr,
                           Q_Bz_curr, Q_By_curr, Q_Bx_curr, Bnorm2_curr, c02_curr, ca2_curr, K, divgamma,
                           fz_rho, fz_mz, fz_my, fz_mx, fz_E, fz_Bz, fz_By, fz_Bx);
        }

        // B. Flux Y: Top Neighbor (cache_idx_prev_y) -> Current
        if (col_pos >= ghost_size && valid_range_x && valid_range_z) {
            DATATYPE Q_rho_zmin, inv_Q_rho_zmin, Q_ux_zmin, Q_uy_zmin, Q_uz_zmin, Q_p_zmin;
            DATATYPE Q_Bx_zmin, Q_By_zmin, Q_Bz_zmin, Bnorm2_zmin;

            // Stride Z: Use cache_idx_prev_y
            DATATYPE U_rho_ymin = pipe_U_rho_ymin; //cache_U_rho[cache_idx_prev_y];
            DATATYPE U_E_ymin   = pipe_U_E_ymin  ; //cache_U_E[cache_idx_prev_y];
            DATATYPE U_mx_ymin  = pipe_U_mx_ymin ; //cache_U_mx[cache_idx_prev_y];
            DATATYPE U_my_ymin  = pipe_U_my_ymin ; //cache_U_my[cache_idx_prev_y];
            DATATYPE U_mz_ymin  = pipe_U_mz_ymin ; //cache_U_mz[cache_idx_prev_y];
            DATATYPE U_Bx_ymin  = pipe_U_Bx_ymin ; //cache_U_Bx[cache_idx_prev_y];
            DATATYPE U_By_ymin  = pipe_U_By_ymin ; //cache_U_By[cache_idx_prev_y];
            DATATYPE U_Bz_ymin  = pipe_U_Bz_ymin ; //cache_U_Bz[cache_idx_prev_y];

            // Reuse back variables for Top
            core_math_primitive(U_rho_ymin, U_mx_ymin, U_my_ymin, U_mz_ymin, U_E_ymin, U_Bx_ymin, U_By_ymin, U_Bz_ymin, gamma_minus_one,
                                Q_rho_zmin, inv_Q_rho_zmin, Q_ux_zmin, Q_uy_zmin, Q_uz_zmin, Q_p_zmin,
                                Q_Bx_zmin, Q_By_zmin, Q_Bz_zmin, Bnorm2_zmin);

            if (col_pos == ghost_size) { // Top Wall
                // const size_t bc_idx = NBVAR * ((row_pos - ghost_size) * local_NB_Z + (dep_pos - ghost_size));
                // U_rho_ymin = d_BC_ymin[bc_idx + ID];
                // U_mx_ymin  = d_BC_ymin[bc_idx + IU];
                // U_my_ymin  = d_BC_ymin[bc_idx + IV];
                // U_mz_ymin  = d_BC_ymin[bc_idx + IW];
                // U_E_ymin   = d_BC_ymin[bc_idx + IP];
                // U_Bx_ymin  = d_BC_ymin[bc_idx + BX];
                // U_By_ymin  = d_BC_ymin[bc_idx + BY];
                // U_Bz_ymin  = d_BC_ymin[bc_idx + BZ];
                const size_t bc_idx_vec = ((row_pos - ghost_size) * local_NB_Z + (dep_pos - ghost_size));
                StateBlock wall_data = reinterpret_cast<const StateBlock*>(d_BC_ymin)[bc_idx_vec];

                U_rho_ymin = wall_data[ID];
                U_mx_ymin  = wall_data[IU];
                U_my_ymin  = wall_data[IV];
                U_mz_ymin  = wall_data[IW];
                U_E_ymin   = wall_data[IP];
                U_Bx_ymin  = wall_data[BX];
                U_By_ymin  = wall_data[BY];
                U_Bz_ymin  = wall_data[BZ];
                core_math_primitive(U_rho_ymin, U_mx_ymin, U_my_ymin, U_mz_ymin, U_E_ymin, U_Bx_ymin, U_By_ymin, U_Bz_ymin, gamma_minus_one,
                                    Q_rho_zmin, inv_Q_rho_zmin, Q_ux_zmin, Q_uy_zmin, Q_uz_zmin, Q_p_zmin,
                                    Q_Bx_zmin, Q_By_zmin, Q_Bz_zmin, Bnorm2_zmin);
            }
            
            DATATYPE c02_zmin, ca2_zmin;
            ca_co_computations(gamma, Q_p_zmin, inv_Q_rho_zmin, Bnorm2_zmin, c02_zmin, ca2_zmin);

            // Flux Y: Swap UX/UY, BX/BY
            compute_fluxes(Q_rho_zmin, inv_Q_rho_zmin, Q_uy_zmin, Q_ux_zmin, Q_uz_zmin, Q_p_zmin, Q_By_zmin, Q_Bx_zmin, Q_Bz_zmin,
                           Bnorm2_zmin, c02_zmin, ca2_zmin, Q_rho_curr, inv_Q_rho_curr, Q_uy_curr, Q_ux_curr, Q_uz_curr, Q_p_curr,
                           Q_By_curr, Q_Bx_curr, Q_Bz_curr, Bnorm2_curr, c02_curr, ca2_curr, K, divgamma,
                           fy_rho, fy_my, fy_mx, fy_mz, fy_E, fy_By, fy_Bx, fy_Bz);
        }

        // C. Flux X: Left Neighbor (cache_idx_prev_x) -> Current
        if (row_pos >= ghost_size && valid_range_y && valid_range_z) {
            // Stride YZ: Use cache_idx_prev_x
            DATATYPE Q_rho_zmin, inv_Q_rho_zmin, Q_ux_zmin, Q_uy_zmin, Q_uz_zmin, Q_p_zmin;
            DATATYPE Q_Bx_zmin, Q_By_zmin, Q_Bz_zmin, Bnorm2_zmin;

            DATATYPE U_rho_xmin = pipe_U_rho_xmin; // cache_U_rho[cache_idx_prev_x];
            DATATYPE U_E_xmin   = pipe_U_E_xmin  ; // cache_U_E[cache_idx_prev_x];
            DATATYPE U_mx_xmin  = pipe_U_mx_xmin ; // cache_U_mx[cache_idx_prev_x];
            DATATYPE U_my_xmin  = pipe_U_my_xmin ; // cache_U_my[cache_idx_prev_x];
            DATATYPE U_mz_xmin  = pipe_U_mz_xmin ; // cache_U_mz[cache_idx_prev_x];
            DATATYPE U_Bx_xmin  = pipe_U_Bx_xmin ; // cache_U_Bx[cache_idx_prev_x];
            DATATYPE U_By_xmin  = pipe_U_By_xmin ; // cache_U_By[cache_idx_prev_x];
            DATATYPE U_Bz_xmin  = pipe_U_Bz_xmin ; // cache_U_Bz[cache_idx_prev_x];

            // Reuse back variables for Left
            core_math_primitive(U_rho_xmin, U_mx_xmin, U_my_xmin, U_mz_xmin, U_E_xmin, U_Bx_xmin, U_By_xmin, U_Bz_xmin, gamma_minus_one,
                                Q_rho_zmin, inv_Q_rho_zmin, Q_ux_zmin, Q_uy_zmin, Q_uz_zmin, Q_p_zmin,
                                Q_Bx_zmin, Q_By_zmin, Q_Bz_zmin, Bnorm2_zmin);

            if (row_pos == ghost_size) { // Left Wall
                //  const size_t bc_idx = NBVAR * ((col_pos - ghost_size) * local_NB_Z + (dep_pos - ghost_size));
                //  U_rho_xmin = d_BC_xmin[bc_idx + ID];
                //  U_mx_xmin  = d_BC_xmin[bc_idx + IU];
                //  U_my_xmin  = d_BC_xmin[bc_idx + IV];
                //  U_mz_xmin  = d_BC_xmin[bc_idx + IW];
                //  U_E_xmin   = d_BC_xmin[bc_idx + IP];
                //  U_Bx_xmin  = d_BC_xmin[bc_idx + BX];
                //  U_By_xmin  = d_BC_xmin[bc_idx + BY];
                //  U_Bz_xmin  = d_BC_xmin[bc_idx + BZ];
                const size_t bc_idx_vec = ((col_pos - ghost_size) * local_NB_Z + (dep_pos - ghost_size));
                StateBlock wall_data = reinterpret_cast<const StateBlock*>(d_BC_xmin)[bc_idx_vec];

                U_rho_xmin = wall_data[ID];
                U_mx_xmin  = wall_data[IU];
                U_my_xmin  = wall_data[IV];
                U_mz_xmin  = wall_data[IW];
                U_E_xmin   = wall_data[IP];
                U_Bx_xmin  = wall_data[BX];
                U_By_xmin  = wall_data[BY];
                U_Bz_xmin  = wall_data[BZ];
                core_math_primitive(U_rho_xmin, U_mx_xmin, U_my_xmin, U_mz_xmin, U_E_xmin, U_Bx_xmin, U_By_xmin, U_Bz_xmin, gamma_minus_one,
                                     Q_rho_zmin, inv_Q_rho_zmin, Q_ux_zmin, Q_uy_zmin, Q_uz_zmin, Q_p_zmin,
                                     Q_Bx_zmin, Q_By_zmin, Q_Bz_zmin, Bnorm2_zmin);
            }
            
            DATATYPE c02_zmin, ca2_zmin;
            ca_co_computations(gamma, Q_p_zmin, inv_Q_rho_zmin, Bnorm2_zmin, c02_zmin, ca2_zmin);

            // Flux X: No Swap
            compute_fluxes(Q_rho_zmin, inv_Q_rho_zmin, Q_ux_zmin, Q_uy_zmin, Q_uz_zmin, Q_p_zmin, Q_Bx_zmin, Q_By_zmin, Q_Bz_zmin,
                           Bnorm2_zmin, c02_zmin, ca2_zmin, Q_rho_curr, inv_Q_rho_curr, Q_ux_curr, Q_uy_curr, Q_uz_curr, Q_p_curr,
                           Q_Bx_curr, Q_By_curr, Q_Bz_curr, Bnorm2_curr, c02_curr, ca2_curr, K, divgamma,
                           fx_rho, fx_mx, fx_my, fx_mz, fx_E, fx_Bx, fx_By, fx_Bz);
        }

        // --- 4. Buffer Updates (Backward Resolution) ---

        // A. Resolve Z-Dependency (Update cell l-1)
        DATATYPE val_z_rho = reg_prev_rho - (flux_z_valid ? DtDz * fz_rho : ZERO);
        DATATYPE val_z_mx  = reg_prev_mx  - (flux_z_valid ? DtDz * fz_mx  : ZERO);
        DATATYPE val_z_my  = reg_prev_my  - (flux_z_valid ? DtDz * fz_my  : ZERO);
        DATATYPE val_z_mz  = reg_prev_mz  - (flux_z_valid ? DtDz * fz_mz  : ZERO);
        DATATYPE val_z_E   = reg_prev_E   - (flux_z_valid ? DtDz * fz_E   : ZERO);
        DATATYPE val_z_Bx  = reg_prev_Bx  - (flux_z_valid ? DtDz * fz_Bx  : ZERO);
        DATATYPE val_z_By  = reg_prev_By  - (flux_z_valid ? DtDz * fz_By  : ZERO);
        DATATYPE val_z_Bz  = reg_prev_Bz  - (flux_z_valid ? DtDz * fz_Bz  : ZERO);

        // if (l > 0) {
        // const idx_AC_TYPE cache_idx_prev_z = (l - 1) & (CACHE_SIZE - 1);
        // L is always > 0, as we start the for loop with l=1.
        temp_z_rho[cache_idx_prev_z_Z] = val_z_rho;
        temp_z_mx [cache_idx_prev_z_Z] = val_z_mx;
        temp_z_my [cache_idx_prev_z_Z] = val_z_my;
        temp_z_mz [cache_idx_prev_z_Z] = val_z_mz;
        temp_z_E  [cache_idx_prev_z_Z] = val_z_E;
        temp_z_Bx [cache_idx_prev_z_Z] = val_z_Bx;
        temp_z_By [cache_idx_prev_z_Z] = val_z_By;
        temp_z_Bz [cache_idx_prev_z_Z] = val_z_Bz;
        // }

        // B. Resolve Y-Dependency (Update cell l-z_stride)
        DATATYPE val_y_rho = temp_z_rho[cache_idx_prev_y_Z] - (flux_y_valid ? DtDy * fy_rho : ZERO);
        DATATYPE val_y_mx  = temp_z_mx [cache_idx_prev_y_Z] - (flux_y_valid ? DtDy * fy_mx  : ZERO);
        DATATYPE val_y_my  = temp_z_my [cache_idx_prev_y_Z] - (flux_y_valid ? DtDy * fy_my  : ZERO);
        DATATYPE val_y_mz  = temp_z_mz [cache_idx_prev_y_Z] - (flux_y_valid ? DtDy * fy_mz  : ZERO);
        DATATYPE val_y_E   = temp_z_E  [cache_idx_prev_y_Z] - (flux_y_valid ? DtDy * fy_E   : ZERO);
        DATATYPE val_y_Bx  = temp_z_Bx [cache_idx_prev_y_Z] - (flux_y_valid ? DtDy * fy_Bx  : ZERO);
        DATATYPE val_y_By  = temp_z_By [cache_idx_prev_y_Z] - (flux_y_valid ? DtDy * fy_By  : ZERO);
        DATATYPE val_y_Bz  = temp_z_Bz [cache_idx_prev_y_Z] - (flux_y_valid ? DtDy * fy_Bz  : ZERO);

        if (l >= z_stride){
            temp_y_rho[cache_idx_prev_y] = val_y_rho;
            temp_y_mx [cache_idx_prev_y] = val_y_mx;
            temp_y_my [cache_idx_prev_y] = val_y_my;
            temp_y_mz [cache_idx_prev_y] = val_y_mz;
            temp_y_E  [cache_idx_prev_y] = val_y_E;
            temp_y_Bx [cache_idx_prev_y] = val_y_Bx;
            temp_y_By [cache_idx_prev_y] = val_y_By;
            temp_y_Bz [cache_idx_prev_y] = val_y_Bz;
        }

        // --- 5. Forwarding & Prime Next Cycle ---
        if (is_computable) {
            reg_prev_rho = U_rho_curr + DtDx * fx_rho + DtDy * fy_rho + DtDz * fz_rho;
            reg_prev_mx  = U_mx_curr  + DtDx * fx_mx  + DtDy * fy_mx  + DtDz * fz_mx;
            reg_prev_my  = U_my_curr  + DtDx * fx_my  + DtDy * fy_my  + DtDz * fz_my;
            reg_prev_mz  = U_mz_curr  + DtDx * fx_mz  + DtDy * fy_mz  + DtDz * fz_mz;
            reg_prev_E   = U_E_curr   + DtDx * fx_E   + DtDy * fy_E   + DtDz * fz_E;
            reg_prev_Bx  = U_Bx_curr  + DtDx * fx_Bx  + DtDy * fy_Bx  + DtDz * fz_Bx;
            reg_prev_By  = U_By_curr  + DtDx * fx_By  + DtDy * fy_By  + DtDz * fz_By;
            reg_prev_Bz  = U_Bz_curr  + DtDx * fx_Bz  + DtDy * fy_Bz  + DtDz * fz_Bz;
        } else {
            reg_prev_rho = U_rho_curr;
            reg_prev_mx  = U_mx_curr;
            reg_prev_my  = U_my_curr;
            reg_prev_mz  = U_mz_curr;
            reg_prev_E   = U_E_curr;
            reg_prev_Bx  = U_Bx_curr;
            reg_prev_By  = U_By_curr;
            reg_prev_Bz  = U_Bz_curr;
        }

        // --- 9. Update Forwarding Registers ---
        // placed here so we don't need to forward the value until the kernel very end.
        reg_last_U_rho = U_rho_curr;
        reg_last_U_E   = U_E_curr;
        reg_last_U_mx  = U_mx_curr;
        reg_last_U_my  = U_my_curr;
        reg_last_U_mz  = U_mz_curr;
        reg_last_U_Bx  = U_Bx_curr;
        reg_last_U_By  = U_By_curr;
        reg_last_U_Bz  = U_Bz_curr;

        // --- 6. Finalize Cell (Update l - zy_stride) ---
        if (finalize_valid) {
            DATATYPE U_rho_next = temp_y_rho[cache_idx_prev_x] - DtDx * fx_rho;
            DATATYPE U_mx_next  = temp_y_mx [cache_idx_prev_x] - DtDx * fx_mx;
            DATATYPE U_my_next  = temp_y_my [cache_idx_prev_x] - DtDx * fx_my;
            DATATYPE U_mz_next  = temp_y_mz [cache_idx_prev_x] - DtDx * fx_mz;
            DATATYPE U_E_next   = temp_y_E  [cache_idx_prev_x] - DtDx * fx_E;
            DATATYPE U_Bx_next  = temp_y_Bx [cache_idx_prev_x] - DtDx * fx_Bx;
            DATATYPE U_By_next  = temp_y_By [cache_idx_prev_x] - DtDx * fx_By;
            DATATYPE U_Bz_next  = temp_y_Bz [cache_idx_prev_x] - DtDx * fx_Bz;

            idx_AC_TYPE idx_next = l - zy_stride;

            d_rhoE_next[2*idx_next]   = U_rho_next;
            d_rhoE_next[2*idx_next+1] = U_E_next;
            d_uv_next  [2*idx_next]   = U_mx_next;
            d_uv_next  [2*idx_next+1] = U_my_next;
            d_wBx_next [2*idx_next]   = U_mz_next;
            d_wBx_next [2*idx_next+1] = U_Bx_next;
            d_ByBz_next[2*idx_next]   = U_By_next;
            d_ByBz_next[2*idx_next+1] = U_Bz_next;

            // --- 7. Boundary Updates ---
            size_t f_row = row_pos - 1;
            size_t f_col = col_pos;
            size_t f_dep = dep_pos;

            bool valid_next_x = f_row >= ghost_size && f_row < local_NB_X + ghost_size;
            bool valid_next_y = f_col >= ghost_size && f_col < local_NB_Y + ghost_size;
            bool valid_next_z = f_dep >= ghost_size && f_dep < local_NB_Z + ghost_size;

            const size_t bc_off_x = ((f_col - ghost_size) * local_NB_Z + (f_dep - ghost_size));
            const size_t bc_off_y = ((f_row - ghost_size) * local_NB_Z + (f_dep - ghost_size));
            const size_t bc_off_z = ((f_row - ghost_size) * local_NB_Y + (f_col - ghost_size));

            // auto write_bc = [&](DATATYPE *d_BC, size_t off) {
            //     d_BC[off + ID] = U_rho_next;
            //     d_BC[off + IU] = U_mx_next;
            //     d_BC[off + IV] = U_my_next;
            //     d_BC[off + IW] = U_mz_next;
            //     d_BC[off + IP] = U_E_next;
            //     d_BC[off + BX] = U_Bx_next;
            //     d_BC[off + BY] = U_By_next;
            //     d_BC[off + BZ] = U_Bz_next;
            // };
            auto write_bc = [&](DATATYPE *d_BC, size_t off_vec, StateBlock out_data) {
                reinterpret_cast<StateBlock *>(d_BC)[off_vec] = out_data;
            };

            StateBlock out_data{
                U_rho_next, // 0: ID
                U_E_next,   // 1: IP
                U_mx_next,  // 2: IU
                U_my_next,  // 3: IV
                U_mz_next,  // 4: IW
                U_Bx_next,  // 5: BX
                U_By_next,  // 6: BY
                U_Bz_next   // 7: BZ
            };
            if (f_row == ghost_size && valid_next_y && valid_next_z) write_bc(d_BC_xmin, bc_off_x, out_data);
            if (f_row == local_NB_X + ghost_size - 1 && valid_next_y && valid_next_z) write_bc(d_BC_xmax, bc_off_x, out_data);
            if (f_col == ghost_size && valid_next_x && valid_next_z) write_bc(d_BC_ymin, bc_off_y, out_data);
            if (f_col == local_NB_Y + ghost_size - 1 && valid_next_x && valid_next_z) write_bc(d_BC_ymax, bc_off_y, out_data);
            if (f_dep == ghost_size && valid_next_x && valid_next_y) write_bc(d_BC_zmin, bc_off_z, out_data);
            if (f_dep == local_NB_Z + ghost_size - 1 && valid_next_x && valid_next_y) write_bc(d_BC_zmax, bc_off_z, out_data);

            // --- 8. Time Step ---
            if (valid_next_x && valid_next_y && valid_next_z) {
                DATATYPE Q_rho = U_rho_next, inv_Q_rho = ONE / U_rho_next;
                DATATYPE Q_ux = U_mx_next * inv_Q_rho, Q_uy = U_my_next * inv_Q_rho, Q_uz = U_mz_next * inv_Q_rho;
                DATATYPE temp_e = Q_ux*Q_ux + Q_uy*Q_uy + Q_uz*Q_uz;
                DATATYPE Bnorm2 = U_Bx_next*U_Bx_next + U_By_next*U_By_next + U_Bz_next*U_Bz_next;
                DATATYPE Q_p = gamma_minus_one * (U_E_next - HALF * (U_rho_next * temp_e + Bnorm2));

                DATATYPE va2 = Bnorm2 * inv_Q_rho;
                DATATYPE cs2 = gamma * Q_p * inv_Q_rho;
                DATATYPE c_f = SQRT(cs2 + va2);
                DATATYPE speed = c_f + SQRT(temp_e);
                max_speed = MMAX(speed, max_speed);
            }
        }
    }

    *Dt_next = C_min / max_speed;
}

extern "C" double launcher(const DATATYPE *__restrict__ d_rhoE, const DATATYPE *__restrict__ d_uv,
                                   const DATATYPE *__restrict__ d_wBx, const DATATYPE *__restrict__ d_ByBz,
                                   DATATYPE *__restrict__ d_rhoE_next, DATATYPE *__restrict__ d_uv_next,
                                   DATATYPE *__restrict__ d_wBx_next, DATATYPE *__restrict__ d_ByBz_next,
                                   DATATYPE *__restrict__ d_BC_xmin, DATATYPE *__restrict__ d_BC_xmax,
                                   DATATYPE *__restrict__ d_BC_ymin, DATATYPE *__restrict__ d_BC_ymax,
                                   DATATYPE *__restrict__ d_BC_zmin, DATATYPE *__restrict__ d_BC_zmax,
                                   DATATYPE *__restrict__ Dt_next, const DATATYPE C_min, const DATATYPE gamma,
                                   const DATATYPE gamma_minus_one, const DATATYPE divgamma, const DATATYPE K,
                                   const size_t NB_X, const size_t NB_Y, const size_t NB_Z, const DATATYPE &DtDx,
                                   const DATATYPE &DtDy, const DATATYPE &DtDz, sycl::queue queue)
{
    const NB_AC_TYPE local_NB_X = NB_X > 1 ? NB_X : 1;
    const NB_AC_TYPE local_NB_Y = NB_Y > 1 ? NB_Y : 1;
    const NB_AC_TYPE local_NB_Z = NB_Z > 1 ? NB_Z : 1;

    struct timespec fpga_mh3d_compute_t1, fpga_mh3d_compute_t2;

    #ifdef REPORT
    queue.submit([&](sycl::handler &h) {
        h.single_task([=]() [[intel::kernel_args_restrict]][[intel::scheduler_target_fmax_mhz(230)]] {
            kernel_mh3d_fvm(d_rhoE, d_uv, d_wBx, d_ByBz, d_rhoE_next, d_uv_next, d_wBx_next, d_ByBz_next,
                            d_BC_xmin, d_BC_xmax, d_BC_ymin, d_BC_ymax, d_BC_zmin, d_BC_zmax, K, gamma,
                            gamma_minus_one, divgamma, local_NB_X, local_NB_Y, local_NB_Z, DtDx, DtDy, DtDz, C_min,
                            Dt_next);
        });
    });
    queue.wait();
#else

    /* --------------------- */
    /* - Hydro computation - */
    /* --------------------- */
    clock_gettime(CLOCK_MONOTONIC, &fpga_mh3d_compute_t1);
    queue.submit([&](sycl::handler &h) {
        h.single_task([=]() [[intel::kernel_args_restrict]][[intel::scheduler_target_fmax_mhz(230)]] {
            kernel_mh3d_fvm(d_rhoE, d_uv, d_wBx, d_ByBz, d_rhoE_next, d_uv_next, d_wBx_next, d_ByBz_next,
                            d_BC_xmin, d_BC_xmax, d_BC_ymin, d_BC_ymax, d_BC_zmin, d_BC_zmax, K, gamma,
                            gamma_minus_one, divgamma, local_NB_X, local_NB_Y, local_NB_Z, DtDx, DtDy, DtDz, C_min,
                            Dt_next);
        });
    });
    queue.wait();
    clock_gettime(CLOCK_MONOTONIC, &fpga_mh3d_compute_t2);
#endif

    // Timers
    double fpga_mh3d_compute = get_time_us(fpga_mh3d_compute_t1, fpga_mh3d_compute_t2);
    return fpga_mh3d_compute;
}
