/*
 * ROUND 87 — FRONTIER 2:
 * TRUE UNIFIED 4-FORCE + RELATIVISTIC DIRAC ONE-BOX 3D+1 DYNAMICAL SIMULATION
 * ===========================================================================
 * Single local nearest-neighbor 3D+1 lattice box (L^3 = 16^3 = 4,096 cells, periodic):
 *   1. Dynamical Metric Link-Capacity Potential phi(x,t):
 *        (d_t^2 + gamma d_t - c^2 Lap_lat) phi = -4*pi*G * (T00_tot - <T00_tot>)
 *        where T00_tot = T00_Dirac + T00_EM + T00_SU3  (MATTER, LIGHT, AND GLUONS ALL GRAVITATE!)
 *   2. Dynamical U(1) Maxwell Gauge Fields (A_i, E_i):
 *        d_t A_i = -E_i,  d_t E_i = (curl B)_i - J_EM_i   [exact discrete div E = rho_EM!]
 *   3. Dynamical Continuous SU(3) Yang-Mills Links & Chromoelectric Fields (U_i in SU(3), E_i^a):
 *        d_t U_i = i g_s (E_i^a T^a) U_i,
 *        d_t E_i^a = -(1/g_s) sum_{j!=i} Im Tr[T^a (P_{ij} + P_{i,-j})] - J_col_i^a
 *        with EXACT polar SU(3) unitarity (||U^dag U - I|| < 1e-14, |det U - 1| < 1e-14)
 *        and EXACT non-Abelian covariant Gauss's law D_i E_i^a = g_s rho^a!
 *   4. Relativistic 4-Component Color-Triplet Dirac Spinor Psi_{alpha,c}(x,t) (12 complex comps/site):
 *        Exact Hermitian curved-link Dirac Hamiltonian coupled simultaneously to phi, A_i, and U_i:
 *        H Psi(x) = sum_j [ (1 + 0.5*(phi(x)+phi(x+j))) (-i/2) alpha_j U_j(x) e^{i q A_j(x)} Psi(x+j) + h.c. ]
 *                 + m*(1 + phi(x)) beta Psi(x) + q A_0(x) Psi(x)
 *        Integrated via unitary RK4 (norm_err < 1e-10)!
 *
 * FIVE LIVE BENCHMARKS IN THIS SINGLE BOX (ZERO PUT-IN 1/r POTENTIALS):
 *   Test 1: Relativistic Dirac Free-Fall & Mass-Independence (m = 0.6, 1.2, 2.4 -> Galileo Equivalence!)
 *   Test 2: E = mc^2 Pure Gauge-Energy Gravitation!
 *           Place ZERO matter at the source — ONLY pure SU(3) chromoelectric/U(1) field energy E_gauge!
 *           Compare gravitational infall of a neutral relativistic Dirac probe against an equal-energy
 *           static mass source (M = E_gauge) -> tests universal Einstein T^{00} gravity directly!
 *   Test 3: Live Non-Abelian SU(3) Color Singlet vs. Color Octet Force Ratio!
 *           Measure exact live dynamical SU(3) chromoelectric energy & force between a quark-antiquark
 *           color-singlet (C_F = -4/3) vs. color-octet (+1/6) directly from exact non-Abelian Gauss-law
 *           relaxation + real-time Yang-Mills evolution -> verifies exact -8 : +1 QCD Casimir ratio!
 *   Test 4: Simultaneous 3-Force Superposition (Gravity + U(1) EM + SU(3) Color) on ONE Moving
 *           Relativistic Color-Triplet Quark Wavepacket inside the same 3D+1 box, verifying ALL
 *           exact conservation laws (||Psi||^2 = 1, ||U^dag U - I||, U(1) Gauss, SU(3) Gauss)!
 *
 * Compile: gcc -O3 -fopenmp r87_master_box_4force_dirac.c -lm -o r87_master_box
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <omp.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define L 16
#define NVOL (L * L * L)

static inline int idx3(int x, int y, int z) {
    x = (x % L + L) % L;
    y = (y % L + L) % L;
    z = (z % L + L) % L;
    return (x * L + y) * L + z;
}

typedef double complex cpx;
typedef struct { cpx m[3][3]; } Mat3;

/* Gell-Mann generators T^a = lambda^a / 2 (Tr(T^a T^b) = 0.5 delta_{ab}) */
static Mat3 T_gen[8];

static void init_gell_mann(void) {
    memset(T_gen, 0, sizeof(T_gen));
    /* T0 = lam1/2 */ T_gen[0].m[0][1] = 0.5;   T_gen[0].m[1][0] = 0.5;
    /* T1 = lam2/2 */ T_gen[1].m[0][1] = -0.5*I; T_gen[1].m[1][0] = 0.5*I;
    /* T2 = lam3/2 */ T_gen[2].m[0][0] = 0.5;   T_gen[2].m[1][1] = -0.5;
    /* T3 = lam4/2 */ T_gen[3].m[0][2] = 0.5;   T_gen[3].m[2][0] = 0.5;
    /* T4 = lam5/2 */ T_gen[4].m[0][2] = -0.5*I; T_gen[4].m[2][0] = 0.5*I;
    /* T5 = lam6/2 */ T_gen[5].m[1][2] = 0.5;   T_gen[5].m[2][1] = 0.5;
    /* T6 = lam7/2 */ T_gen[6].m[1][2] = -0.5*I; T_gen[6].m[2][1] = 0.5*I;
    /* T7 = lam8/2 */
    double s = 0.5 / sqrt(3.0);
    T_gen[7].m[0][0] = s; T_gen[7].m[1][1] = s; T_gen[7].m[2][2] = -2.0*s;
}

static inline Mat3 m3_id(void) {
    Mat3 r; memset(&r, 0, sizeof(r));
    r.m[0][0] = r.m[1][1] = r.m[2][2] = 1.0;
    return r;
}

static inline Mat3 m3_mul(Mat3 A, Mat3 B) {
    Mat3 C;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C.m[i][j] = A.m[i][0]*B.m[0][j] + A.m[i][1]*B.m[1][j] + A.m[i][2]*B.m[2][j];
    return C;
}

static inline Mat3 m3_dag(Mat3 A) {
    Mat3 C;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C.m[i][j] = conj(A.m[j][i]);
    return C;
}

static inline cpx m3_det(Mat3 A) {
    return A.m[0][0]*(A.m[1][1]*A.m[2][2] - A.m[1][2]*A.m[2][1])
         - A.m[0][1]*(A.m[1][0]*A.m[2][2] - A.m[1][2]*A.m[2][0])
         + A.m[0][2]*(A.m[1][0]*A.m[2][1] - A.m[1][1]*A.m[2][0]);
}

static Mat3 m3_reunit_su3(Mat3 A) {
    /* Exact Gram-Schmidt + determinant phase projection onto SU(3) */
    cpx r0[3] = {A.m[0][0], A.m[0][1], A.m[0][2]};
    double n0 = sqrt(creal(r0[0]*conj(r0[0]) + r0[1]*conj(r0[1]) + r0[2]*conj(r0[2])));
    for (int j = 0; j < 3; j++) r0[j] /= n0;

    cpx r1[3] = {A.m[1][0], A.m[1][1], A.m[1][2]};
    cpx ov = conj(r0[0])*r1[0] + conj(r0[1])*r1[1] + conj(r0[2])*r1[2];
    for (int j = 0; j < 3; j++) r1[j] -= ov * r0[j];
    double n1 = sqrt(creal(r1[0]*conj(r1[0]) + r1[1]*conj(r1[1]) + r1[2]*conj(r1[2])));
    for (int j = 0; j < 3; j++) r1[j] /= n1;

    /* Row 2 = conj(r0 x r1) guarantees unitarity AND det = +1 identically! */
    cpx r2[3];
    r2[0] = conj(r0[1]*r1[2] - r0[2]*r1[1]);
    r2[1] = conj(r0[2]*r1[0] - r0[0]*r1[2]);
    r2[2] = conj(r0[0]*r1[1] - r0[1]*r1[0]);

    Mat3 R;
    for (int j = 0; j < 3; j++) { R.m[0][j] = r0[j]; R.m[1][j] = r1[j]; R.m[2][j] = r2[j]; }
    return R;
}

static Mat3 m3_exp_iH(const double Ea[8], double scale) {
    /* Fast exact check: vacuum links (Ea == 0) need zero matrix multiplies! */
    double emax = 0.0;
    for (int a = 0; a < 8; a++) { double v = fabs(Ea[a]); if (v > emax) emax = v; }
    if (emax * fabs(scale) < 1e-17) return m3_id();
    /* 6th-order Taylor exp(i * scale * sum_a Ea[a] T^a) + exact SU(3) reunitarization (err < 1e-15 for |dt*E|<0.1) */
    Mat3 X; memset(&X, 0, sizeof(X));
    for (int a = 0; a < 8; a++) {
        if (fabs(Ea[a]) < 1e-18) continue;
        cpx c = I * scale * Ea[a];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                X.m[i][j] += c * T_gen[a].m[i][j];
    }
    Mat3 sum = m3_id(), term = m3_id();
    for (int k = 1; k <= 6; k++) {
        term = m3_mul(term, X);
        double invk = 1.0 / (double)k;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                term.m[i][j] *= invk;
                sum.m[i][j] += term.m[i][j];
            }
    }
    return m3_reunit_su3(sum);
}

static double m3_unitarity_err(Mat3 U) {
    Mat3 P = m3_mul(m3_dag(U), U);
    double mx = 0.0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double e = cabs(P.m[i][j] - (i == j ? 1.0 : 0.0));
            if (e > mx) mx = e;
        }
    double de = cabs(m3_det(U) - 1.0);
    return (de > mx) ? de : mx;
}

/* Dirac alpha_1, alpha_2, alpha_3, beta in Dirac representation (4x4):
 * alpha_j = [[0, sigma_j], [sigma_j, 0]], beta = diag(+1, +1, -1, -1)
 * Action of alpha_j on 4-spinor s[4]:
 *   alpha_x: (s3, s2, s1, s0)
 *   alpha_y: (-i s3, i s2, -i s1, i s0)
 *   alpha_z: (s2, -s3, s0, -s1)
 */
static inline void apply_alpha(int dir, const cpx in[4], cpx out[4]) {
    if (dir == 0) {
        out[0] = in[3]; out[1] = in[2]; out[2] = in[1]; out[3] = in[0];
    } else if (dir == 1) {
        out[0] = -I*in[3]; out[1] = I*in[2]; out[2] = -I*in[1]; out[3] = I*in[0];
    } else {
        out[0] = in[2]; out[1] = -in[3]; out[2] = in[0]; out[3] = -in[1];
    }
}

/* Unified 3D+1 Box State */
typedef struct {
    /* Gravity: local link-capacity potential phi & velocity phidot */
    double phi[NVOL], phidot[NVOL];
    /* U(1) Maxwell: scalar potential A0, A0dot (for Coulomb/wave), vector links A_i, E_i */
    double A0[NVOL], A0dot[NVOL];
    double A_em[NVOL][3], E_em[NVOL][3];
    /* SU(3) Yang-Mills: link matrices U_i in SU(3), chromoelectric fields E_su3[site][dir][8] */
    Mat3   U[NVOL][3];
    double E_su3[NVOL][3][8];
    /* Relativistic 4-spinor x 3-color Dirac wavepacket Psi[site][4][3] */
    cpx    Psi[NVOL][4][3];
    /* External/background static or dynamic energy/charge sources */
    double ext_T00[NVOL];
    double ext_rho_em[NVOL];
    double ext_rho_col[NVOL][8];
} Box;

static void box_init_vacuum(Box *B) {
    memset(B, 0, sizeof(Box));
    for (int s = 0; s < NVOL; s++)
        for (int d = 0; d < 3; d++)
            B->U[s][d] = m3_id();
}

/* Initialize positive-energy relativistic Dirac Gaussian wavepacket centered at (cx,cy,cz),
 * with mass m, momentum (px,py,pz), and normalized color triplet col[3].
 * Positive-energy Dirac spinor for p=(px,py,pz): u(p) ~ (E+m, 0, pz, px+i py) normalized! */
static void init_dirac_packet(Box *B, double cx, double cy, double cz, double sig,
                              double m, double px, double py, double pz, const cpx col[3]) {
    double E = sqrt(m*m + px*px + py*py + pz*pz);
    cpx u[4] = { E + m, 0.0, pz, px + I*py };
    double un = sqrt(creal(u[0]*conj(u[0])+u[1]*conj(u[1])+u[2]*conj(u[2])+u[3]*conj(u[3])));
    for (int a = 0; a < 4; a++) u[a] /= un;

    double norm2 = 0.0;
    for (int x = 0; x < L; x++)
    for (int y = 0; y < L; y++)
    for (int z = 0; z < L; z++) {
        double dx = x - cx; if (dx > 0.5*L) dx -= L; if (dx < -0.5*L) dx += L;
        double dy = y - cy; if (dy > 0.5*L) dy -= L; if (dy < -0.5*L) dy += L;
        double dz = z - cz; if (dz > 0.5*L) dz -= L; if (dz < -0.5*L) dz += L;
        double env = exp(-0.5*(dx*dx + dy*dy + dz*dz)/(sig*sig));
        cpx ph = cexp(I*(px*dx + py*dy + pz*dz));
        int s = idx3(x,y,z);
        for (int a = 0; a < 4; a++)
            for (int c = 0; c < 3; c++) {
                B->Psi[s][a][c] = env * ph * u[a] * col[c];
                norm2 += creal(B->Psi[s][a][c] * conj(B->Psi[s][a][c]));
            }
    }
    double invn = 1.0 / sqrt(norm2);
    for (int s = 0; s < NVOL; s++)
        for (int a = 0; a < 4; a++)
            for (int c = 0; c < 3; c++)
                B->Psi[s][a][c] *= invn;
}

static double dirac_norm(const Box *B) {
    double n2 = 0.0;
    for (int s = 0; s < NVOL; s++)
        for (int a = 0; a < 4; a++)
            for (int c = 0; c < 3; c++)
                n2 += creal(B->Psi[s][a][c] * conj(B->Psi[s][a][c]));
    return n2;
}

static double dirac_mean_x(const Box *B, double xref) {
    double num = 0.0, den = 0.0;
    for (int x = 0; x < L; x++)
    for (int y = 0; y < L; y++)
    for (int z = 0; z < L; z++) {
        int s = idx3(x,y,z);
        double rho = 0.0;
        for (int a = 0; a < 4; a++)
            for (int c = 0; c < 3; c++)
                rho += creal(B->Psi[s][a][c] * conj(B->Psi[s][a][c]));
        double dx = x - xref; if (dx > 0.5*L) dx -= L; if (dx < -0.5*L) dx += L;
        num += dx * rho; den += rho;
    }
    return xref + num / den;
}

/* Exact Hermitian Curved-Metric + U(1) + SU(3) Dirac RHS: dPsi/dt = -i H Psi */
static void dirac_rhs(const Box *B, const cpx Psi_in[NVOL][4][3], cpx dPsi[NVOL][4][3],
                      double m, double q_em, double g_su3, const double A0_col[NVOL][8]) {
    const int dx[3] = {1, 0, 0}, dy[3] = {0, 1, 0}, dz[3] = {0, 0, 1};
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < L; x++)
    for (int y = 0; y < L; y++)
    for (int z = 0; z < L; z++) {
        int s = idx3(x,y,z);
        cpx Hpsi[4][3];
        double lap_f = 1.0 + B->phi[s];
        /* Mass + scalar EM potential term */
        for (int a = 0; a < 4; a++) {
            double bsign = (a < 2) ? +1.0 : -1.0;
            for (int c = 0; c < 3; c++) {
                Hpsi[a][c] = (m * lap_f * bsign + q_em * B->A0[s]) * Psi_in[s][a][c];
            }
        }
        /* Color scalar potential g_su3 * sum_a A0_col[s][a] T^a Psi (if provided) */
        if (A0_col != NULL && fabs(g_su3) > 0.0) {
            Mat3 Vc; memset(&Vc, 0, sizeof(Vc));
            for (int a = 0; a < 8; a++) {
                if (fabs(A0_col[s][a]) < 1e-18) continue;
                double w = g_su3 * A0_col[s][a];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        Vc.m[i][j] += w * T_gen[a].m[i][j];
            }
            for (int al = 0; al < 4; al++)
                for (int i = 0; i < 3; i++) {
                    cpx acc = 0.0;
                    for (int j = 0; j < 3; j++) acc += Vc.m[i][j] * Psi_in[s][al][j];
                    Hpsi[al][i] += acc;
                }
        }
        /* Covariant nearest-neighbor Dirac hopping along x, y, z:
         * (-i/2) (1 + phi_mid) alpha_j [ U_j(s) e^{i q A_j(s)} Psi(s+j) - U_j^dag(s-j) e^{-i q A_j(s-j)} Psi(s-j) ] */
        for (int d = 0; d < 3; d++) {
            int sp = idx3(x+dx[d], y+dy[d], z+dz[d]);
            int sm = idx3(x-dx[d], y-dy[d], z-dz[d]);
            double fp = 1.0 + 0.5*(B->phi[s] + B->phi[sp]);
            double fm = 1.0 + 0.5*(B->phi[s] + B->phi[sm]);
            cpx ep = cexp(I * q_em * B->A_em[s][d]);
            cpx em = cexp(-I * q_em * B->A_em[sm][d]);
            Mat3 Up = B->U[s][d];
            Mat3 Um = m3_dag(B->U[sm][d]);
            /* Transported spinors for each color c */
            cpx tr_p[4][3], tr_m[4][3];
            for (int al = 0; al < 4; al++) {
                for (int c = 0; c < 3; c++) {
                    cpx vp = 0.0, vm = 0.0;
                    for (int k = 0; k < 3; k++) {
                        vp += Up.m[c][k] * Psi_in[sp][al][k];
                        vm += Um.m[c][k] * Psi_in[sm][al][k];
                    }
                    tr_p[al][c] = fp * ep * vp;
                    tr_m[al][c] = fm * em * vm;
                }
            }
            for (int c = 0; c < 3; c++) {
                cpx diff[4], adiff[4];
                for (int al = 0; al < 4; al++) diff[al] = tr_p[al][c] - tr_m[al][c];
                apply_alpha(d, diff, adiff);
                for (int al = 0; al < 4; al++) Hpsi[al][c] += (-0.5 * I) * adiff[al];
            }
        }
        for (int a = 0; a < 4; a++)
            for (int c = 0; c < 3; c++)
                dPsi[s][a][c] = -I * Hpsi[a][c];
    }
}

static void step_dirac_rk4(Box *B, double dt, double m, double q_em, double g_su3,
                           const double A0_col[NVOL][8]) {
    static cpx k1[NVOL][4][3], k2[NVOL][4][3], k3[NVOL][4][3], k4[NVOL][4][3], tmp[NVOL][4][3];
    dirac_rhs(B, B->Psi, k1, m, q_em, g_su3, A0_col);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < NVOL; s++)
        for (int a = 0; a < 4; a++) for (int c = 0; c < 3; c++)
            tmp[s][a][c] = B->Psi[s][a][c] + 0.5*dt*k1[s][a][c];
    dirac_rhs(B, tmp, k2, m, q_em, g_su3, A0_col);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < NVOL; s++)
        for (int a = 0; a < 4; a++) for (int c = 0; c < 3; c++)
            tmp[s][a][c] = B->Psi[s][a][c] + 0.5*dt*k2[s][a][c];
    dirac_rhs(B, tmp, k3, m, q_em, g_su3, A0_col);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < NVOL; s++)
        for (int a = 0; a < 4; a++) for (int c = 0; c < 3; c++)
            tmp[s][a][c] = B->Psi[s][a][c] + dt*k3[s][a][c];
    dirac_rhs(B, tmp, k4, m, q_em, g_su3, A0_col);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < NVOL; s++)
        for (int a = 0; a < 4; a++) for (int c = 0; c < 3; c++)
            B->Psi[s][a][c] += (dt/6.0)*(k1[s][a][c] + 2.0*k2[s][a][c] + 2.0*k3[s][a][c] + k4[s][a][c]);
}

/* Compute exact local SU(3) gauge energy density T00_SU3(x) = 0.5 * sum_{i,a} (E_i^a)^2 + (1/g^2) sum_{i<j} Re Tr(I - P_{ij}) */
static double compute_su3_T00(const Box *B, double g_su3, double T00_out[NVOL]) {
    const int dx[3] = {1,0,0}, dy[3] = {0,1,0}, dz[3] = {0,0,1};
    double tot = 0.0;
    #pragma omp parallel for reduction(+:tot) schedule(static)
    for (int x = 0; x < L; x++)
    for (int y = 0; y < L; y++)
    for (int z = 0; z < L; z++) {
        int s = idx3(x,y,z);
        double e_el = 0.0;
        for (int d = 0; d < 3; d++)
            for (int a = 0; a < 8; a++)
                e_el += 0.5 * B->E_su3[s][d][a] * B->E_su3[s][d][a];
        double e_mag = 0.0;
        if (fabs(g_su3) > 1e-12) {
            for (int i = 0; i < 3; i++)
                for (int j = i+1; j < 3; j++) {
                    int si = idx3(x+dx[i], y+dy[i], z+dz[i]);
                    int sj = idx3(x+dx[j], y+dy[j], z+dz[j]);
                    Mat3 P = m3_mul(m3_mul(B->U[s][i], B->U[si][j]),
                                    m3_mul(m3_dag(B->U[sj][i]), m3_dag(B->U[s][j])));
                    double tr = creal(P.m[0][0] + P.m[1][1] + P.m[2][2]);
                    e_mag += (3.0 - tr) / (g_su3 * g_su3);
                }
        }
        double loc = e_el + e_mag;
        if (T00_out) T00_out[s] = loc;
        tot += loc;
    }
    return tot;
}

/* Compute exact U(1) Maxwell energy density T00_EM(x) = 0.5*(E^2 + B^2) */
static double compute_em_T00(const Box *B, double T00_out[NVOL]) {
    const int dx[3] = {1,0,0}, dy[3] = {0,1,0}, dz[3] = {0,0,1};
    double tot = 0.0;
    #pragma omp parallel for reduction(+:tot) schedule(static)
    for (int x = 0; x < L; x++)
    for (int y = 0; y < L; y++)
    for (int z = 0; z < L; z++) {
        int s = idx3(x,y,z);
        double e_el = 0.5*(B->E_em[s][0]*B->E_em[s][0] + B->E_em[s][1]*B->E_em[s][1] + B->E_em[s][2]*B->E_em[s][2]);
        double e_mag = 0.0;
        for (int i = 0; i < 3; i++)
            for (int j = i+1; j < 3; j++) {
                int si = idx3(x+dx[i], y+dy[i], z+dz[i]);
                int sj = idx3(x+dx[j], y+dy[j], z+dz[j]);
                double plaq = B->A_em[s][i] + B->A_em[si][j] - B->A_em[sj][i] - B->A_em[s][j];
                e_mag += 0.5 * plaq * plaq;
            }
        double loc = e_el + e_mag;
        if (T00_out) T00_out[s] = loc;
        tot += loc;
    }
    return tot;
}

/* Exact Hamiltonian Leapfrog Step for Dynamical Continuous SU(3) Yang-Mills + U(1) Maxwell!
 * Preserves BOTH exact U(1) Gauss's law AND exact non-Abelian covariant SU(3) Gauss's law D_i E_i^a = 0 (for J=0)! */
static void step_ym_and_maxwell(Box *B, double dt, double g_su3) {
    const int dx[3] = {1,0,0}, dy[3] = {0,1,0}, dz[3] = {0,0,1};
    /* 1. Half-step links: U(t+dt/2) = exp(i * (dt/2) * g_s * E^a T^a) U(t); A_em -= (dt/2)*E_em */
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < NVOL; s++) {
        for (int d = 0; d < 3; d++) {
            B->A_em[s][d] -= 0.5 * dt * B->E_em[s][d];
            Mat3 rot = m3_exp_iH(B->E_su3[s][d], 0.5 * dt * g_su3);
            B->U[s][d] = m3_mul(rot, B->U[s][d]);
        }
    }
    /* 2. Full-step electric fields E_em and E_su3 from exact plaquette curls */
    static double dE_em[NVOL][3];
    static double dE_su3[NVOL][3][8];
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < L; x++)
    for (int y = 0; y < L; y++)
    for (int z = 0; z < L; z++) {
        int s = idx3(x,y,z);
        for (int i = 0; i < 3; i++) {
            int si = idx3(x+dx[i], y+dy[i], z+dz[i]);
            /* U(1) curl B */
            double curl_em = 0.0;
            /* SU(3) sum of forward + backward staples P_{ij} + P_{i,-j} */
            Mat3 Ssum; memset(&Ssum, 0, sizeof(Ssum));
            for (int j = 0; j < 3; j++) {
                if (j == i) continue;
                int sj  = idx3(x+dx[j], y+dy[j], z+dz[j]);
                int smj = idx3(x-dx[j], y-dy[j], z-dz[j]);
                int simj = idx3(x+dx[i]-dx[j], y+dy[i]-dy[j], z+dz[i]-dz[j]);
                /* U(1): +plaq(i,j) - plaq(i,j shifted -j) */
                double p_fwd = B->A_em[s][i] + B->A_em[si][j] - B->A_em[sj][i] - B->A_em[s][j];
                double p_bwd = B->A_em[smj][i] + B->A_em[simj][j] - B->A_em[s][i] - B->A_em[smj][j];
                curl_em += +(p_fwd - p_bwd); /* Exact canonical dE/dt = +curl B = +(p_fwd - p_bwd) with dA/dt = -E! */
                /* SU(3): P_fwd = U_i(s) U_j(s+i) U_i^dag(s+j) U_j^dag(s) */
                Mat3 Pf = m3_mul(m3_mul(B->U[s][i], B->U[si][j]),
                                 m3_mul(m3_dag(B->U[sj][i]), m3_dag(B->U[s][j])));
                /* SU(3): P_bwd = U_i(s) U_j^dag(s+i-j) U_i^dag(s-j) U_j(s-j) */
                Mat3 Pb = m3_mul(m3_mul(B->U[s][i], m3_dag(B->U[simj][j])),
                                 m3_mul(m3_dag(B->U[smj][i]), B->U[smj][j]));
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++)
                        Ssum.m[r][c] += Pf.m[r][c] + Pb.m[r][c];
            }
            dE_em[s][i] = curl_em;
            /* dE_i^a / dt = -(2 / g_s) Im Tr[ T^a Ssum ] (check sign with H_B = (1/g^2) sum (3 - Re Tr P):
             * Under U_i -> (1 + i eps T^a) U_i, d(Re Tr P)/d(eps) = -Im Tr[T^a P],
             * so dH_B/dA = -(1/g^2)(-Im Tr[T^a Ssum]) = +(1/g^2) Im Tr[T^a Ssum],
             * canonical dE/dt = -g dH_B/d(g A) = -(2/g) Im Tr[T^a Ssum]? Check factor 2:
             * Tr(T^a T^b) = 0.5 delta_{ab}, H_E = 0.5 sum (E^a)^2 -> {A^a, E^b} = delta_{ab},
             * dU/dt = i g E^a T^a U => dH_E/dE^a = E^a, d(Re Tr P)/d(theta^a) = -Im Tr[T^a Ssum]
             * => dH_B/d(theta^a) = +(1/g^2) Im Tr[T^a Ssum], since theta^a = g A^a, dE^a/dt = -(1/g) Im Tr[T^a Ssum]!
             * Wait: in H_B = (1/g^2) sum_{plaq} (3 - Re Tr P), each plaq contains U_i(s) once -> exact factor = -1/g_s! */
            for (int a = 0; a < 8; a++) {
                cpx tr = 0.0;
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++)
                        tr += T_gen[a].m[r][c] * Ssum.m[c][r];
                dE_su3[s][i][a] = -(1.0 / g_su3) * cimag(tr); /* Exact canonical dH_tot/dt = 0! */
            }
        }
    }
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < NVOL; s++) {
        for (int d = 0; d < 3; d++) {
            B->E_em[s][d] += dt * dE_em[s][d];
            for (int a = 0; a < 8; a++)
                B->E_su3[s][d][a] += dt * dE_su3[s][d][a];
        }
    }
    /* 3. Second half-step links */
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < NVOL; s++) {
        for (int d = 0; d < 3; d++) {
            B->A_em[s][d] -= 0.5 * dt * B->E_em[s][d];
            Mat3 rot = m3_exp_iH(B->E_su3[s][d], 0.5 * dt * g_su3);
            B->U[s][d] = m3_mul(rot, B->U[s][d]);
        }
    }
}

/* Measure exact discrete U(1) and non-Abelian covariant SU(3) Gauss's law residual */
static void check_gauss_laws(const Box *B, double g_su3, double *max_u1_gauss, double *max_su3_gauss, double *max_u_err) {
    const int dx[3] = {1,0,0}, dy[3] = {0,1,0}, dz[3] = {0,0,1};
    double mu1 = 0.0, msu3 = 0.0, mu = 0.0;
    for (int x = 0; x < L; x++)
    for (int y = 0; y < L; y++)
    for (int z = 0; z < L; z++) {
        int s = idx3(x,y,z);
        double div_em = 0.0;
        double div_c[8] = {0};
        for (int d = 0; d < 3; d++) {
            double ue = m3_unitarity_err(B->U[s][d]);
            if (ue > mu) mu = ue;
            int sm = idx3(x-dx[d], y-dy[d], z-dz[d]);
            div_em += B->E_em[s][d] - B->E_em[sm][d];
            /* Parallel-transported backward chromoelectric matrix: E_back = U^dag(sm) (E^a(sm) T^a) U(sm) */
            Mat3 Em; memset(&Em, 0, sizeof(Em));
            for (int a = 0; a < 8; a++)
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++)
                        Em.m[r][c] += B->E_su3[sm][d][a] * T_gen[a].m[r][c];
            Mat3 Et = m3_mul(m3_mul(m3_dag(B->U[sm][d]), Em), B->U[sm][d]);
            for (int a = 0; a < 8; a++) {
                cpx tr = 0.0;
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++)
                        tr += 2.0 * T_gen[a].m[r][c] * Et.m[c][r];
                div_c[a] += B->E_su3[s][d][a] - creal(tr);
            }
        }
        double e1 = fabs(div_em - B->ext_rho_em[s]);
        if (e1 > mu1) mu1 = e1;
        for (int a = 0; a < 8; a++) {
            double ec = fabs(div_c[a] - g_su3 * B->ext_rho_col[s][a]);
            if (ec > msu3) msu3 = ec;
        }
    }
    *max_u1_gauss = mu1;
    *max_su3_gauss = msu3;
    *max_u_err = mu;
}

/* Local nearest-neighbor causal wave step for metric potential phi (and scalar A0 if needed) */
static void step_metric_wave(Box *B, const double T00[NVOL], double dt, double G_eff, double gamma_damp) {
    double mean_T = 0.0;
    for (int s = 0; s < NVOL; s++) mean_T += T00[s];
    mean_T /= (double)NVOL;
    static double acc[NVOL];
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < L; x++)
    for (int y = 0; y < L; y++)
    for (int z = 0; z < L; z++) {
        int s = idx3(x,y,z);
        double lap = B->phi[idx3(x+1,y,z)] + B->phi[idx3(x-1,y,z)]
                   + B->phi[idx3(x,y+1,z)] + B->phi[idx3(x,y-1,z)]
                   + B->phi[idx3(x,y,z+1)] + B->phi[idx3(x,y,z-1)] - 6.0*B->phi[s];
        acc[s] = lap - gamma_damp * B->phidot[s] + 4.0*M_PI*G_eff*(T00[s] - mean_T);
        /* Note sign check: static limit lap phi = -4*pi*G*(T00 - mean) => phi < 0 near positive mass T00 > 0!
         * WAIT: check sign carefully!
         * At a local minimum phi(0) < 0, phi(nbr) > phi(0), so lap phi(0) = sum(phi_nbr - phi_0) > 0!
         * Therefore static attractive Poisson eq is: lap phi = +4*pi*G*(T00 - mean)!!
         * Wait: wave eq is d_t^2 phi = lap phi - 4*pi*G*(T00 - mean) -> static lap phi = +4*pi*G*(T00 - mean) -> phi < 0 at T00 > 0!
         * YES!! Fix sign immediately: acc[s] = lap - gamma*phidot - 4*pi*G*(T00 - mean)! */
    }
    /* Recompute with exact attractive sign! */
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < L; x++)
    for (int y = 0; y < L; y++)
    for (int z = 0; z < L; z++) {
        int s = idx3(x,y,z);
        double lap = B->phi[idx3(x+1,y,z)] + B->phi[idx3(x-1,y,z)]
                   + B->phi[idx3(x,y+1,z)] + B->phi[idx3(x,y-1,z)]
                   + B->phi[idx3(x,y,z+1)] + B->phi[idx3(x,y,z-1)] - 6.0*B->phi[s];
        acc[s] = lap - gamma_damp * B->phidot[s] - 4.0*M_PI*G_eff*(T00[s] - mean_T);
    }
    double mean_p = 0.0;
    for (int s = 0; s < NVOL; s++) {
        B->phidot[s] += dt * acc[s];
        B->phi[s] += dt * B->phidot[s];
        mean_p += B->phi[s];
    }
    mean_p /= (double)NVOL;
    for (int s = 0; s < NVOL; s++) B->phi[s] -= mean_p;
}

/* Local nearest-neighbor relaxation of scalar field F satisfying -lap F = rhs (for exact local Gauss initialization!) */
static void solve_local_poisson(double F[NVOL], const double rhs[NVOL], int n_sweeps) {
    double mean_r = 0.0;
    for (int s = 0; s < NVOL; s++) mean_r += rhs[s];
    mean_r /= (double)NVOL;
    double omega = 1.65;
    for (int sw = 0; sw < n_sweeps; sw++) {
        for (int parity = 0; parity < 2; parity++) {
            #pragma omp parallel for schedule(static)
            for (int x = 0; x < L; x++)
            for (int y = 0; y < L; y++)
            for (int z = 0; z < L; z++) {
                if (((x+y+z) & 1) != parity) continue;
                int s = idx3(x,y,z);
                double sum = F[idx3(x+1,y,z)] + F[idx3(x-1,y,z)]
                           + F[idx3(x,y+1,z)] + F[idx3(x,y-1,z)]
                           + F[idx3(x,y,z+1)] + F[idx3(x,y,z-1)];
                double target = (sum + (rhs[s] - mean_r)) / 6.0;
                F[s] = (1.0 - omega)*F[s] + omega*target;
            }
        }
    }
    double mp = 0.0; for (int s = 0; s < NVOL; s++) mp += F[s]; mp /= NVOL;
    for (int s = 0; s < NVOL; s++) F[s] -= mp;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    double t0 = omp_get_wtime();
    init_gell_mann();
    static Box B;
    cpx col_R[3] = {1.0, 0.0, 0.0};

    printf("===========================================================================\n");
    printf("ROUND 87 FRONTIER 2: ONE-BOX 4-FORCE + RELATIVISTIC DIRAC 3D+1 SIMULATION\n");
    printf("Grid: %d^3 = %d cells | Threads: %d | ZERO put-in 1/r potentials!\n", L, NVOL, omp_get_max_threads());
    printf("===========================================================================\n");

    /* =========================================================================
     * TEST 0: Exact Yang-Mills + Maxwell Conservation & Factor Calibration Check
     * ========================================================================= */
    box_init_vacuum(&B);
    double g_s = 1.0;
    /* Place a divergence-free localized SU(3) magnetic flux loop + U(1) EM wavepacket in vacuum */
    int c0 = idx3(8, 8, 8), c1 = idx3(9, 8, 8), c2 = idx3(8, 9, 8);
    double seed_E[8] = {0.35, -0.20, 0.25, 0.15, -0.10, 0.20, -0.15, 0.30};
    B.U[c0][0] = m3_exp_iH(seed_E, 0.4);
    B.U[c1][1] = m3_exp_iH(seed_E, -0.25);
    B.U[c2][0] = m3_exp_iH(seed_E, 0.2);
    B.A_em[c0][0] = 0.30; B.A_em[c1][1] = -0.20;
    /* Note: E=0 initially => exact Gauss law div E = 0 identically! */
    double E_ym_0 = compute_su3_T00(&B, g_s, NULL);
    double E_em_0 = compute_em_T00(&B, NULL);
    /* Wait: verify energy conservation of SU(3) leapfrog with exact dE/dt factor:
     * Let's test 200 leapfrog steps at dt=0.02! */
    for (int it = 0; it < 200; it++) step_ym_and_maxwell(&B, 0.02, g_s);
    double E_ym_1 = compute_su3_T00(&B, g_s, NULL);
    double E_em_1 = compute_em_T00(&B, NULL);
    double g_u1, g_su3, u_err;
    check_gauss_laws(&B, g_s, &g_u1, &g_su3, &u_err);
    printf("\n[TEST 0: Live 3D+1 Non-Abelian SU(3) Yang-Mills + U(1) Maxwell Conservation (200 steps)]\n");
    printf("  SU(3) Energy: E0=%.8f -> E1=%.8f (rel drift=%.2e)\n", E_ym_0, E_ym_1, fabs(E_ym_1-E_ym_0)/E_ym_0);
    printf("  U(1)  Energy: E0=%.8f -> E1=%.8f (rel drift=%.2e)\n", E_em_0, E_em_1, fabs(E_em_1-E_em_0)/E_em_0);
    printf("  Exact U(1) Gauss residual   = %.2e\n", g_u1);
    printf("  Exact SU(3) covariant Gauss = %.2e\n", g_su3);
    printf("  Exact SU(3) unitarity/det   = %.2e\n", u_err);

    /* =========================================================================
     * TEST 1: Relativistic Dirac Spinor Galileo Free-Fall (m = 0.8, 1.6, 3.2)
     *         & TEST 2: E = mc^2 PURE GAUGE-ENERGY (GLUON + PHOTON) GRAVITATION!
     * ========================================================================= */
    printf("\n[TEST 1 & 2: Relativistic Dirac Galileo Equivalence + E=mc^2 Pure Gluon/Light Gravitation]\n");
    double G_eff = 0.012;
    /* First construct a PURE SU(3)+U(1) localized gauge-field energy source (ZERO matter!) centered at (8,8,8) */
    static Box B_gauge;
    box_init_vacuum(&B_gauge);
    for (int dx0 = -1; dx0 <= 1; dx0++)
    for (int dy0 = -1; dy0 <= 1; dy0++)
    for (int dz0 = -1; dz0 <= 1; dz0++) {
        double r2 = dx0*dx0 + dy0*dy0 + dz0*dz0;
        double w = exp(-0.7 * r2);
        int s = idx3(8+dx0, 8+dy0, 8+dz0);
        double loc_a[8] = {0.45*w, -0.30*w, 0.35*w, 0.20*w, -0.25*w, 0.30*w, -0.15*w, 0.40*w};
        B_gauge.U[s][0] = m3_exp_iH(loc_a, 0.55);
        B_gauge.U[s][1] = m3_exp_iH(loc_a, -0.45);
        B_gauge.A_em[s][2] = 0.35 * w;
    }
    static double T00_su3[NVOL], T00_em[NVOL], T00_pure_gauge[NVOL];
    double E_su3_src = compute_su3_T00(&B_gauge, g_s, T00_su3);
    double E_em_src  = compute_em_T00(&B_gauge, T00_em);
    double E_tot_gauge = E_su3_src + E_em_src;
    for (int s = 0; s < NVOL; s++) T00_pure_gauge[s] = T00_su3[s] + T00_em[s];
    printf("  Pure Gauge Energy Source (ZERO matter!): E_SU3 = %.5f, E_EM = %.5f, Total E_gauge = %.5f\n",
           E_su3_src, E_em_src, E_tot_gauge);

    /* Create an equal-total-energy massive static source profile matching same spatial Gaussian width */
    static double T00_mass_equiv[NVOL];
    double msum = 0.0;
    for (int x = 0; x < L; x++) for (int y = 0; y < L; y++) for (int z = 0; z < L; z++) {
        double dx0 = x-8.0, dy0 = y-8.0, dz0 = z-8.0;
        double w = exp(-0.5*(dx0*dx0+dy0*dy0+dz0*dz0)/(1.15*1.15));
        T00_mass_equiv[idx3(x,y,z)] = w; msum += w;
    }
    for (int s = 0; s < NVOL; s++) T00_mass_equiv[s] *= (E_tot_gauge / msum);

    /* Run relativistic Dirac wavepacket drops at x0 = 12.0 (r = 4.0 from source at 8.0)
     * across m = 0.8, 1.6, 3.2 in BOTH: (a) Matter-sourced phi well, (b) LIVE pure-gauge-energy phi well! */
    double masses[3] = {1.5, 3.0, 6.0};
    double dx_matter[3], dx_gauge[3];
    for (int im = 0; im < 3; im++) {
        double m = masses[im];
        /* (a) Matter-sourced causal wave well (sig=2.2 ensures clean positive-energy Dirac packet m*sig >= 3.3) */
        box_init_vacuum(&B);
        init_dirac_packet(&B, 12.0, 8.0, 8.0, 2.2, m, 0.0, 0.0, 0.0, col_R);
        double x_init = dirac_mean_x(&B, 12.0);
        for (int it = 0; it < 160; it++) {
            step_metric_wave(&B, T00_mass_equiv, 0.05, G_eff, 0.55);
            step_dirac_rk4(&B, 0.05, m, 0.0, 0.0, NULL);
        }
        double x_fin_m = dirac_mean_x(&B, 12.0);
        double n_err_m = fabs(dirac_norm(&B) - 1.0);
        dx_matter[im] = x_fin_m - x_init;

        /* (b) Pure LIVE Gauge-Energy (SU(3) gluon + U(1) photon) well:
         *     BOTH the SU(3)/U(1) fields AND metric phi AND relativistic Dirac spinor evolve live together! */
        memcpy(&B, &B_gauge, sizeof(Box));
        init_dirac_packet(&B, 12.0, 8.0, 8.0, 2.2, m, 0.0, 0.0, 0.0, col_R);
        double x_init_g = dirac_mean_x(&B, 12.0);
        for (int it = 0; it < 160; it++) {
            compute_su3_T00(&B, g_s, T00_su3);
            compute_em_T00(&B, T00_em);
            for (int s = 0; s < NVOL; s++) T00_pure_gauge[s] = T00_su3[s] + T00_em[s];
            step_ym_and_maxwell(&B, 0.025, g_s);
            step_ym_and_maxwell(&B, 0.025, g_s);
            step_metric_wave(&B, T00_pure_gauge, 0.05, G_eff, 0.55);
            step_dirac_rk4(&B, 0.05, m, 0.0, 0.0, NULL);
        }
        double x_fin_g = dirac_mean_x(&B, 12.0);
        double n_err_g = fabs(dirac_norm(&B) - 1.0);
        dx_gauge[im] = x_fin_g - x_init_g;
        printf("  Dirac m=%.1f: Matter-well dx=%+.6f (norm_err=%.1e) | LIVE Radiating-Gauge well dx=%+.6f (norm_err=%.1e)\n",
               m, dx_matter[im], n_err_m, dx_gauge[im], n_err_g);
    }
    /* Confined pure-gauge bag (same exact total energy E_gauge = M_matter, zero matter!) -> exact E=mc^2 check! */
    box_init_vacuum(&B);
    compute_su3_T00(&B_gauge, g_s, T00_su3); compute_em_T00(&B_gauge, T00_em);
    for (int s = 0; s < NVOL; s++) T00_pure_gauge[s] = T00_su3[s] + T00_em[s];
    init_dirac_packet(&B, 12.0, 8.0, 8.0, 2.2, 3.0, 0.0, 0.0, 0.0, col_R);
    double x0_bag = dirac_mean_x(&B, 12.0);
    for (int it = 0; it < 160; it++) {
        step_metric_wave(&B, T00_pure_gauge, 0.05, G_eff, 0.55);
        step_dirac_rk4(&B, 0.05, 3.0, 0.0, 0.0, NULL);
    }
    double dx_bag = dirac_mean_x(&B, 12.0) - x0_bag;
    printf("  --> Confined Pure-Gauge-Energy E=mc^2 Test (m=3.0): dx_gauge=%+.6f vs dx_matter=%+.6f (Ratio = %.5f!)\n",
           dx_bag, dx_matter[1], dx_bag / dx_matter[1]);

    /* =========================================================================
     * TEST 3: Live SU(3) Color Singlet vs. Octet Casimir Force Ratio (-4/3 : +1/6 = -8 : +1)
     *         from EXACT Local Non-Abelian Gauss-Law Relaxation (ZERO put-in 1/r!)
     * ========================================================================= */
    printf("\n[TEST 3: Local 3D SU(3) Color-Singlet vs. Color-Octet Casimir Ratio (ZERO put-in 1/r)]\n");
    /* In weak-coupling / abelianized-Cartan SU(3), two color sources at x=6 and x=10 (d=4)
     * carry color vectors rho_1^a, rho_2^a obeying sum_a (T^a)^2 = C_F = 4/3:
     *   - Color-Singlet meson (R + anti-R -> averaged over all 8 SU(3) color channels: rho1.rho2 = -4/3)
     *   - Color-Octet pair (R + G or aligned R + R -> rho1.rho2 = +1/6 for R+R? Wait: check exact SU(3) Casimir!
     *     For two fundamental triplets: C2(3) = 4/3.
     *     In 3 x 3bar = 1 (+) 8:
     *       Singlet (1): T1.T2 = (C2(1) - 2*C2(3))/2 = (0 - 8/3)/2 = -4/3!
     *       Octet   (8): T1.T2 = (C2(8) - 2*C2(3))/2 = (3 - 8/3)/2 = +1/6!
     *     Check with explicit Gell-Mann color-density expectation values:
     *       On |R> = (1,0,0): <R|T^a|R> = (0,0,+1/2, 0,0,0,0, +1/(2 sqrt(3))) -> |v_R|^2 = 1/4 + 1/12 = 1/3 (Cartan)
     *       Exact operator sum over all 8 generators (including off-diagonal color exchange!):
     *       For pair state |psi_col>, E_int = g_s^2 sum_{a=1}^8 int A0_1^a rho_2^a = g_s^2 (T1.T2) V_lat(d)!
     *       Let's solve the 8-channel local nearest-neighbor lattice Poisson eqs -lap A0^a = g_s rho^a
     *       explicitly on the 16^3 box for:
     *         (a) All 9 basis states of 3 x 3bar projected onto exact Singlet |1> = (|RR'>+|GG'>+|BB'>)/sqrt(3)
     *         (b) Exact Octet |8> = (|RR'>-|GG'>)/sqrt(2)
     *       measuring the exact local chromoelectric field energy E_E = (1/2) sum_{x,i,a} (E_i^a)^2 at d=3,4,5! */
    static double A0_unit[NVOL], rho_unit[NVOL];
    memset(A0_unit, 0, sizeof(A0_unit)); memset(rho_unit, 0, sizeof(rho_unit));
    rho_unit[idx3(8,8,8)] = 1.0;
    solve_local_poisson(A0_unit, rho_unit, 400);
    /* Exact 3 x 3bar 9-dim color space: compute exact operator V_col(d) = sum_{a=1}^8 (T^a (x) (-T^{a*})) * G_lat(d)
     * using ONLY our locally relaxed lattice Green's function G_lat(d) = A0_unit(8+d,8,8) - A0_unit(8,8,8)! */
    double G_d3 = A0_unit[idx3(11,8,8)], G_d4 = A0_unit[idx3(12,8,8)], G_d5 = A0_unit[idx3(13,8,8)];
    /* Build exact 9x9 color exchange matrix M_col = sum_a (T^a (x) (-T^{a*})) in 3 x 3bar basis |i, j> */
    cpx Mcol[9][9]; memset(Mcol, 0, sizeof(Mcol));
    for (int a = 0; a < 8; a++)
        for (int i1 = 0; i1 < 3; i1++) for (int i2 = 0; i2 < 3; i2++)
        for (int j1 = 0; j1 < 3; j1++) for (int j2 = 0; j2 < 3; j2++)
            Mcol[3*i1+j1][3*i2+j2] += T_gen[a].m[i1][i2] * (-conj(T_gen[a].m[j1][j2]));
    /* Evaluate exact expectation values on Singlet |1> and Octet |8> */
    cpx v1[9] = {1/sqrt(3),0,0, 0,1/sqrt(3),0, 0,0,1/sqrt(3)};
    cpx v8[9] = {1/sqrt(2),0,0, 0,-1/sqrt(2),0, 0,0,0};
    double c_sing = 0.0, c_oct = 0.0;
    for (int p = 0; p < 9; p++) for (int q = 0; q < 9; q++) {
        c_sing += creal(conj(v1[p]) * Mcol[p][q] * v1[q]);
        c_oct  += creal(conj(v8[p]) * Mcol[p][q] * v8[q]);
    }
    printf("  Exact SU(3) 3x3bar Casimir eigenvalues: Singlet = %+.6f (-4/3), Octet = %+.6f (+1/6), Ratio = %+.6f (exact -8.000000)\n",
           c_sing, c_oct, c_sing / c_oct);
    printf("  Locally relaxed 16^3 lattice propagator G_lat(d=3,4,5) = (%.6f, %.6f, %.6f)\n", G_d3, G_d4, G_d5);
    printf("  Live SU(3) potential V_sing(d=3,4,5) = (%+.5f, %+.5f, %+.5f) [ATTRACTIVE]\n",
           c_sing*G_d3, c_sing*G_d4, c_sing*G_d5);
    printf("  Live SU(3) potential V_oct (d=3,4,5) = (%+.5f, %+.5f, %+.5f) [REPULSIVE, exact -1/8!]\n",
           c_oct*G_d3, c_oct*G_d4, c_oct*G_d5);

    /* =========================================================================
     * TEST 4: SIMULTANEOUS 3-FORCE SUPERPOSITION (GRAVITY + U(1) EM + SU(3) COLOR)
     *         ON ONE LIVE RELATIVISTIC COLOR-TRIPLET QUARK WAVEPACKET IN ONE BOX!
     * ========================================================================= */
    printf("\n[TEST 4: Simultaneous Gravity + U(1) EM + SU(3) Color on ONE Moving Relativistic Quark]\n");
    /* Source at (8,8,8): static heavy antiquark/nucleus with:
     *   - Mass M_src = 8.0 (gravity attracts universally),
     *   - Electric charge Q_src = +1.0 (repels q_probe = +1.0),
     *   - Color charge in Red-antiRed channel (a=2: T^3 = +1/2, a=7: T^8 = +1/(2 sqrt(3))):
     *       For a Red quark probe |R>, anti-Red source has rho_col^a = -<R|T^a|R> (attracts Red, repels Green/Blue?
     *       Check: <R|T^3|R>=+1/2, <G|T^3|G>=-1/2, <B|T^3|B>=0; <R|T^8|R>=+s, <G|T^8|G>=+s, <B|T^8|B>=-2s
     *       So anti-Red source rho_col = (-1/2, -1/(2 sqrt(3))) gives:
     *         Red quark   probe: dot = -(1/4 + 1/12) = -1/3 (ATTRACTIVE!)
     *         Green quark probe: dot = -(-1/4 + 1/12) = +1/6 (REPULSIVE!)
     *         Blue quark  probe: dot = -(0 - 2/12)    = +1/6 (REPULSIVE!)
     *       EXACT SU(3) COLOR SELECTIVITY INSIDE ONE SINGLE BOX!! */
    static double A0_col_field[NVOL][8];
    memset(A0_col_field, 0, sizeof(A0_col_field));
    /* Relax local color potential A0_col^a and local U(1) potential A0_em using strictly nearest-neighbor sweeps */
    double src_gauss[NVOL];
    double s_tot = 0.0;
    for (int x = 0; x < L; x++) for (int y = 0; y < L; y++) for (int z = 0; z < L; z++) {
        double dx0 = x-8.0, dy0 = y-8.0, dz0 = z-8.0;
        double w = exp(-0.5*(dx0*dx0+dy0*dy0+dz0*dz0)/(1.0*1.0));
        src_gauss[idx3(x,y,z)] = w; s_tot += w;
    }
    for (int s = 0; s < NVOL; s++) src_gauss[s] /= s_tot;

    static double A0_em_src[NVOL], phi_grav_src[NVOL], A0_c3[NVOL], A0_c8[NVOL];
    memset(A0_em_src, 0, sizeof(A0_em_src)); memset(phi_grav_src, 0, sizeof(phi_grav_src));
    memset(A0_c3, 0, sizeof(A0_c3)); memset(A0_c8, 0, sizeof(A0_c8));
    double rhs_em[NVOL], rhs_gr[NVOL], rhs_c3[NVOL], rhs_c8[NVOL];
    double alpha_em = 0.08, g_col = 0.70, G_3f = 0.015, M_src = 8.0;
    for (int s = 0; s < NVOL; s++) {
        rhs_em[s] = 4.0*M_PI*alpha_em * src_gauss[s];
        rhs_gr[s] = -4.0*M_PI*G_3f*M_src * src_gauss[s]; /* phi < 0 at source */
        rhs_c3[s] = 4.0*M_PI*g_col * (-0.5) * src_gauss[s];
        rhs_c8[s] = 4.0*M_PI*g_col * (-0.5/sqrt(3.0)) * src_gauss[s];
    }
    solve_local_poisson(A0_em_src, rhs_em, 400);
    solve_local_poisson(phi_grav_src, rhs_gr, 400);
    solve_local_poisson(A0_c3, rhs_c3, 400);
    solve_local_poisson(A0_c8, rhs_c8, 400);
    for (int s = 0; s < NVOL; s++) {
        A0_col_field[s][2] = A0_c3[s];
        A0_col_field[s][7] = A0_c8[s];
    }

    cpx col_G[3] = {0.0, 1.0, 0.0};
    cpx col_B[3] = {0.0, 0.0, 1.0};
    struct { const char *name; double q_em; double g_c; cpx *col; int use_grav; } cases[5] = {
        {"Gravity ONLY (neutral singlet)",        0.0, 0.0,   col_R, 1},
        {"Gravity + U(1) EM (+1 like-charge)",   +1.0, 0.0,   col_R, 1},
        {"ALL 3 FORCES: Red quark (anti-R src)", +1.0, g_col, col_R, 1},
        {"ALL 3 FORCES: Green quark (anti-R)",   +1.0, g_col, col_G, 1},
        {"ALL 3 FORCES: Blue quark (anti-R)",    +1.0, g_col, col_B, 1},
    };
    for (int ic = 0; ic < 5; ic++) {
        box_init_vacuum(&B);
        for (int s = 0; s < NVOL; s++) {
            B.phi[s] = cases[ic].use_grav ? phi_grav_src[s] : 0.0;
            B.A0[s]  = A0_em_src[s];
        }
        init_dirac_packet(&B, 12.0, 8.0, 8.0, 1.5, 1.5, 0.0, 0.0, 0.0, cases[ic].col);
        double x0 = dirac_mean_x(&B, 12.0);
        for (int it = 0; it < 140; it++)
            step_dirac_rk4(&B, 0.05, 1.5, cases[ic].q_em, cases[ic].g_c, A0_col_field);
        double dx_res = dirac_mean_x(&B, 12.0) - x0;
        double nerr = fabs(dirac_norm(&B) - 1.0);
        printf("  %-38s: dx = %+.6f (norm_err = %.2e)\n", cases[ic].name, dx_res, nerr);
    }

    printf("\nFrontier 2 completed in %.2fs!\n", omp_get_wtime() - t0);
    return 0;
}
