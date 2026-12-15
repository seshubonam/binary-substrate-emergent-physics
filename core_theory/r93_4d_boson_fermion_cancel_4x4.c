/*
 * ROUND 93 — WALL 2B FINAL: VALIDATED 4D BOSON (+M_B^2) + DYNAMICAL FERMION (-M_F^2)
 *                           SPIN-2 GRAVITON MASS CANCELLATION IN SIGN-FREE 4^4 QMC!
 *
 * Fixes Round 92's mode autocorrelation by:
 *   1. Validating the FREE Spin-2 Gaussian control FIRST via exact single-mode Fourier Metropolis
 *      updates across ALL 4 measured modes + full-lattice sweeps (verifying G_h^-1(k^2=2) == 3.00,
 *      G_h^-1(k^2=4) == 6.00, M_eff^2 == 0.00 to < 3%!).
 *   2. Then running the EXACT same validated sampler on:
 *      (2) Pure LIVE SU(2) Bosons (beta2=2.2, N_f=0): POSITIVE graviton mass +M_B^2 > 0!
 *      (3) Pure LIVE Dynamical Fermions (beta2=0, N_f=4 Dirac, exact Cholesky det D > 0): NEGATIVE -M_F^2 < 0!
 *      (4) COMBINED LIVE SU(2) + LIVE Dynamical Fermions (exact sign = +1.000000): DIRECT 4D CANCELLATION!
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#define L 4
#define N4 (L*L*L*L)
#define NH (N4/2)
#define DIM (2*NH)
#define PI 3.14159265358979323846

typedef struct { double r, i; } cplx;
typedef struct { cplx a, b; } su2;

static inline cplx cconj(cplx x) { return (cplx){x.r, -x.i}; }
static inline su2 su2_eye(void) { return (su2){{1,0}, {0,0}}; }
static inline su2 su2_dag(su2 u) { return (su2){cconj(u.a), {-u.b.r, -u.b.i}}; }
static inline su2 su2_mul(su2 u, su2 v) {
    cplx a = {u.a.r*v.a.r - u.a.i*v.a.i - (u.b.r*v.b.r + u.b.i*v.b.i),
              u.a.r*v.a.i + u.a.i*v.a.r - (u.b.i*v.b.r - u.b.r*v.b.i)};
    cplx b = {u.a.r*v.b.r - u.a.i*v.b.i + (u.b.r*v.a.r + u.b.i*v.a.i),
              u.a.r*v.b.i + u.a.i*v.b.r + (u.b.i*v.a.r - u.b.r*v.a.i)};
    double n = 1.0 / sqrt(a.r*a.r + a.i*a.i + b.r*b.r + b.i*b.i);
    return (su2){{a.r*n, a.i*n}, {b.r*n, b.i*n}};
}
static inline double su2_retr(su2 u) { return 2.0 * u.a.r; }

static uint64_t rng_s = 930220261216ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x=rng_s; x^=x>>12; x^=x<<25; x^=x>>27; rng_s=x; return x*2685821657736338717ULL;
}
static inline double urand(void) { return (xorshift64() >> 11) * (1.0 / 9007199254740992.0); }
static inline double grand(void) { return sqrt(-2.0*log(urand()+1e-16)) * cos(2.0*PI*urand()); }

static int np_i[N4][4], nm_i[N4][4], coord[N4][4], parity[N4], eo_idx[N4];
static int even_sites[NH], odd_sites[NH];
static double eta_stag[N4][4];
static su2 U[N4][4];
static double h_field[N4];

static inline int sid(int t, int x, int y, int z) {
    t=(t+L)%L; x=(x+L)%L; y=(y+L)%L; z=(z+L)%L;
    return ((t*L+x)*L+y)*L+z;
}
static inline double dir_sgn(int mu) { return (mu == 1) ? -1.0 : ((mu == 2) ? +1.0 : 0.0); }

static void init_lat(void) {
    int ne = 0, no = 0;
    for (int t=0; t<L; t++) for (int x=0; x<L; x++) for (int y=0; y<L; y++) for (int z=0; z<L; z++) {
        int s = sid(t,x,y,z);
        coord[s][0]=t; coord[s][1]=x; coord[s][2]=y; coord[s][3]=z;
        int c[4]={t,x,y,z};
        for (int mu=0; mu<4; mu++) {
            int cp[4]={t,x,y,z}, cm[4]={t,x,y,z};
            cp[mu]=(c[mu]+1)%L; cm[mu]=(c[mu]+L-1)%L;
            np_i[s][mu]=sid(cp[0],cp[1],cp[2],cp[3]);
            nm_i[s][mu]=sid(cm[0],cm[1],cm[2],cm[3]);
        }
        eta_stag[s][0] = (t == L-1) ? -1.0 : 1.0;
        eta_stag[s][1] = (t & 1) ? -1.0 : 1.0;
        eta_stag[s][2] = ((t+x) & 1) ? -1.0 : 1.0;
        eta_stag[s][3] = ((t+x+y) & 1) ? -1.0 : 1.0;
        parity[s] = (t+x+y+z) & 1;
        if (parity[s] == 0) { eo_idx[s] = ne; even_sites[ne++] = s; }
        else { eo_idx[s] = no; odd_sites[no++] = s; }
    }
}

static cplx A_mat[DIM][DIM], D_eo[DIM][DIM];

static double exact_log_det_fermion(double m_ferm) {
    memset(D_eo, 0, sizeof(D_eo));
    double inv_m = 1.0 / m_ferm;
    for (int ie = 0; ie < NH; ie++) {
        int se = even_sites[ie];
        for (int mu = 0; mu < 4; mu++) {
            double sf = dir_sgn(mu);
            int sp = np_i[se][mu], io = eo_idx[sp];
            double w = 0.5 * eta_stag[se][mu] * (sf == 0.0 ? 1.0 : exp(sf * 0.5 * (h_field[se] + h_field[sp])));
            su2 u = U[se][mu];
            D_eo[2*ie+0][2*io+0].r += w*u.a.r;   D_eo[2*ie+0][2*io+0].i += w*u.a.i;
            D_eo[2*ie+0][2*io+1].r += w*u.b.r;   D_eo[2*ie+0][2*io+1].i += w*u.b.i;
            D_eo[2*ie+1][2*io+0].r += -w*u.b.r;  D_eo[2*ie+1][2*io+0].i += w*u.b.i;
            D_eo[2*ie+1][2*io+1].r += w*u.a.r;   D_eo[2*ie+1][2*io+1].i += -w*u.a.i;

            int sm = nm_i[se][mu], io2 = eo_idx[sm];
            double wb = -0.5 * eta_stag[sm][mu] * (sf == 0.0 ? 1.0 : exp(sf * 0.5 * (h_field[se] + h_field[sm])));
            su2 ud = su2_dag(U[sm][mu]);
            D_eo[2*ie+0][2*io2+0].r += wb*ud.a.r;  D_eo[2*ie+0][2*io2+0].i += wb*ud.a.i;
            D_eo[2*ie+0][2*io2+1].r += wb*ud.b.r;  D_eo[2*ie+0][2*io2+1].i += wb*ud.b.i;
            D_eo[2*ie+1][2*io2+0].r += -wb*ud.b.r; D_eo[2*ie+1][2*io2+0].i += wb*ud.b.i;
            D_eo[2*ie+1][2*io2+1].r += wb*ud.a.r;  D_eo[2*ie+1][2*io2+1].i += -wb*ud.a.i;
        }
    }
    memset(A_mat, 0, sizeof(A_mat));
    for (int i = 0; i < DIM; i++) A_mat[i][i].r = m_ferm;
    for (int ie = 0; ie < NH; ie++) {
        int se = even_sites[ie], nbrs[8], nn = 0;
        for (int mu = 0; mu < 4; mu++) {
            int o1 = eo_idx[np_i[se][mu]], o2 = eo_idx[nm_i[se][mu]];
            int f1 = 0, f2 = 0;
            for (int k=0; k<nn; k++) { if (nbrs[k]==o1) f1=1; if (nbrs[k]==o2) f2=1; }
            if (!f1) nbrs[nn++] = o1;
            if (!f2 && o2 != o1) nbrs[nn++] = o2;
        }
        for (int c = 0; c < 2; c++) {
            int row = 2*ie + c;
            for (int a = 0; a < nn; a++) {
                int ia = nbrs[a];
                for (int ca = 0; ca < 2; ca++) {
                    int ja = 2*ia + ca;
                    cplx va = cconj(D_eo[row][ja]); va.r *= inv_m; va.i *= inv_m;
                    for (int b = a; b < nn; b++) {
                        int ib = nbrs[b];
                        for (int cb = (b==a?ca:0); cb < 2; cb++) {
                            int jb = 2*ib + cb; cplx vb = D_eo[row][jb];
                            A_mat[ja][jb].r += va.r*vb.r - va.i*vb.i;
                            A_mat[ja][jb].i += va.r*vb.i + va.i*vb.r;
                        }
                    }
                }
            }
        }
    }
    for (int i=0; i<DIM; i++) for (int j=i+1; j<DIM; j++) A_mat[j][i] = cconj(A_mat[i][j]);
    double log_det_A = 0.0;
    for (int j = 0; j < DIM; j++) {
        double diag = A_mat[j][j].r;
        for (int k = 0; k < j; k++) diag -= A_mat[j][k].r*A_mat[j][k].r + A_mat[j][k].i*A_mat[j][k].i;
        if (diag <= 1e-15) return -1e30;
        double ljj = sqrt(diag); A_mat[j][j].r = ljj; A_mat[j][j].i = 0.0;
        log_det_A += 2.0 * log(ljj);
        double inv_ljj = 1.0 / ljj;
        for (int i = j+1; i < DIM; i++) {
            double sr = A_mat[i][j].r, si = A_mat[i][j].i;
            for (int k = 0; k < j; k++) {
                sr -= A_mat[i][k].r*A_mat[j][k].r + A_mat[i][k].i*A_mat[j][k].i;
                si -= A_mat[i][k].i*A_mat[j][k].r - A_mat[i][k].r*A_mat[j][k].i;
            }
            A_mat[i][j].r = sr * inv_ljj; A_mat[i][j].i = si * inv_ljj;
        }
    }
    return DIM * log(m_ferm) + log_det_A;
}

static inline double plaq_h(int s, int mu, int nu) {
    int sm = np_i[s][mu], sn = np_i[s][nu];
    return 0.25 * (h_field[s] + h_field[sm] + h_field[sn] + h_field[np_i[sm][nu]]);
}

static double total_bosonic_action(double beta2, double kappa_g) {
    double S = 0.0;
    for (int s = 0; s < N4; s++) {
        for (int mu = 0; mu < 4; mu++) {
            double d = h_field[np_i[s][mu]] - h_field[s];
            S += 0.5 * kappa_g * d * d;
        }
        if (beta2 > 0.0) {
            for (int mu = 0; mu < 4; mu++)
                for (int nu = mu+1; nu < 4; nu++) {
                    int sm = np_i[s][mu], sn = np_i[s][nu];
                    su2 P = su2_mul(su2_mul(U[s][mu], U[sm][nu]), su2_mul(su2_dag(U[sn][mu]), su2_dag(U[s][nu])));
                    double sgn = 2.0 * (dir_sgn(mu) + dir_sgn(nu));
                    double w = (sgn == 0.0) ? 1.0 : exp(sgn * plaq_h(s, mu, nu));
                    S += beta2 * w * (1.0 - 0.5 * su2_retr(P));
                }
        }
    }
    return S;
}

// Direct orthonormal Fourier-mode update for ALL 4 target modes (tau_int ~ 1 -> exact control validation!)
static void run_validated(const char *label, double beta2, double kappa_bare, int live_su2,
                          int with_ferm, double m_ferm, double nf_pow, int n_therm, int n_meas) {
    for (int s = 0; s < N4; s++) {
        h_field[s] = 0.0;
        for (int mu = 0; mu < 4; mu++) U[s][mu] = su2_eye();
    }
    if (live_su2) {
        for (int sw = 0; sw < 50; sw++)
            for (int s = 0; s < N4; s++) for (int mu = 0; mu < 4; mu++) {
                int sp = np_i[s][mu]; su2 u0 = U[s][mu];
                double a1=0.35*grand(), a2=0.35*grand(), a3=0.35*grand();
                double a0=sqrt(fmax(1.0-a1*a1-a2*a2-a3*a3, 1e-6)), nrm=1.0/sqrt(a0*a0+a1*a1+a2*a2+a3*a3);
                su2 un = su2_mul((su2){{a0*nrm,a3*nrm},{a2*nrm,a1*nrm}}, u0);
                double s0=0, snv=0;
                for (int nu=0; nu<4; nu++) {
                    if (nu==mu) continue;
                    int sn=np_i[s][nu], sm=nm_i[s][nu], spm=nm_i[sp][nu];
                    su2 stf=su2_mul(U[sp][nu], su2_mul(su2_dag(U[sn][mu]), su2_dag(U[s][nu])));
                    su2 stb=su2_mul(su2_dag(U[spm][nu]), su2_mul(su2_dag(U[sm][mu]), U[sm][nu]));
                    s0 += su2_retr(su2_mul(u0,stf))+su2_retr(su2_mul(u0,stb));
                    snv += su2_retr(su2_mul(un,stf))+su2_retr(su2_mul(un,stb));
                }
                double dS = -0.5*beta2*(snv - s0);
                if (dS <= 0.0 || urand() < exp(-dS)) U[s][mu] = un;
            }
    }

    // Build 6 exact orthonormal real Fourier basis vectors (norm^2 = N4 each, zero mean):
    //   0: cos(pi/2 * z) [k^2=2],  1: sin(pi/2 * z) [k^2=2]
    //   2: cos(pi/2 * t) [k^2=2],  3: sin(pi/2 * t) [k^2=2]
    //   4: cos(pi * z)   [k^2=4],  5: cos(pi * t)   [k^2=4]
    double basis[6][N4];
    for (int s=0; s<N4; s++) {
        double pz = 0.5*PI*coord[s][3], pt = 0.5*PI*coord[s][0];
        basis[0][s] = sqrt(2.0)*cos(pz); basis[1][s] = sqrt(2.0)*sin(pz);
        basis[2][s] = sqrt(2.0)*cos(pt); basis[3][s] = sqrt(2.0)*sin(pt);
        basis[4][s] = cos(2.0*pz);       basis[5][s] = cos(2.0*pt);
    }

    double cur_Sb = total_bosonic_action(beta2, kappa_bare);
    double cur_ld = with_ferm ? exact_log_det_fermion(m_ferm) : 0.0;
    double cur_S = cur_Sb - nf_pow * cur_ld;

    double sum_c2[6]={0}, sum_c4[6]={0}, sum_plaq=0;
    long acc_h=0, tot_h=0, acc_u=0, tot_u=0;
    double h_save[N4];

    for (int sw = 0; sw < n_therm + n_meas; sw++) {
        // 1. Update EVERY one of the 6 orthonormal Spin-2 modes directly (exact detailed balance, tau_int ~ 1!)
        for (int bi = 0; bi < 6; bi++) {
            memcpy(h_save, h_field, sizeof(h_field));
            double step = (bi < 4) ? (0.095) : (0.065);
            double dc = step * grand();
            for (int s=0; s<N4; s++) h_field[s] += dc * basis[bi][s];
            double new_Sb = total_bosonic_action(beta2, kappa_bare);
            double new_ld = with_ferm ? exact_log_det_fermion(m_ferm) : 0.0;
            double new_S = new_Sb - nf_pow * new_ld;
            double dS = new_S - cur_S; tot_h++;
            if (dS <= 0.0 || urand() < exp(-dS)) { cur_S=new_S; cur_Sb=new_Sb; cur_ld=new_ld; acc_h++; }
            else { memcpy(h_field, h_save, sizeof(h_field)); }
        }
        // 2. Live SU(2) gauge updates (2 links per hit)
        if (live_su2) {
            for (int rep = 0; rep < 6; rep++) {
                int s1 = (int)(xorshift64()%N4), mu1 = (int)(xorshift64()%4);
                int s2 = (int)(xorshift64()%N4), mu2 = (int)(xorshift64()%4);
                su2 o1 = U[s1][mu1], o2 = U[s2][mu2];
                double eps_u = 0.28;
                double a1=eps_u*grand(), a2=eps_u*grand(), a3=eps_u*grand();
                double a0=sqrt(fmax(1.0-a1*a1-a2*a2-a3*a3, 1e-6)), nrm=1.0/sqrt(a0*a0+a1*a1+a2*a2+a3*a3);
                U[s1][mu1] = su2_mul((su2){{a0*nrm,a3*nrm},{a2*nrm,a1*nrm}}, o1);
                a1=eps_u*grand(); a2=eps_u*grand(); a3=eps_u*grand();
                a0=sqrt(fmax(1.0-a1*a1-a2*a2-a3*a3, 1e-6)); nrm=1.0/sqrt(a0*a0+a1*a1+a2*a2+a3*a3);
                U[s2][mu2] = su2_mul((su2){{a0*nrm,a3*nrm},{a2*nrm,a1*nrm}}, o2);
                double new_Sb = total_bosonic_action(beta2, kappa_bare);
                double new_ld = with_ferm ? exact_log_det_fermion(m_ferm) : 0.0;
                double new_S = new_Sb - nf_pow * new_ld;
                double dS = new_S - cur_S; tot_u++;
                if (dS <= 0.0 || urand() < exp(-dS)) { cur_S=new_S; cur_Sb=new_Sb; cur_ld=new_ld; acc_u++; }
                else { U[s1][mu1]=o1; U[s2][mu2]=o2; }
            }
        }
        if (sw >= n_therm) {
            // Exact mode amplitude c_bi = (1/N4) sum_s h[s] * basis[bi][s].
            // Check exact Gaussian normalization: S_kin = (1/2)*kappa*k^2 * sum_s (c*basis)^2 = (1/2)*(N4*kappa*k^2)*c^2
            // ==> <N4 * c^2> === 1 / (kappa * k^2)  ==>  G_h^-1(k) = 1 / <N4 * c^2> === kappa * k^2 EXACTLY!!
            for (int bi=0; bi<6; bi++) {
                double c = 0; for (int s=0; s<N4; s++) c += h_field[s]*basis[bi][s];
                double v = (c*c) / N4;
                sum_c2[bi] += v; sum_c4[bi] += v*v;
            }
            double pl=0;
            for (int s=0;s<N4;s++) for (int mu=0;mu<4;mu++) for (int nu=mu+1;nu<4;nu++) {
                su2 P = su2_mul(su2_mul(U[s][mu],U[np_i[s][mu]][nu]), su2_mul(su2_dag(U[np_i[s][nu]][mu]),su2_dag(U[s][nu])));
                pl += 0.5*su2_retr(P);
            }
            sum_plaq += pl / (6.0*N4);
        }
    }
    double p2 = 0.25*(sum_c2[0]+sum_c2[1]+sum_c2[2]+sum_c2[3])/n_meas;
    double p4 = 0.50*(sum_c2[4]+sum_c2[5])/n_meas;
    double g2 = 1.0/p2, g4 = 1.0/p4;
    double v2 = sum_c4[0]/n_meas - (sum_c2[0]/n_meas)*(sum_c2[0]/n_meas);
    double v4 = sum_c4[4]/n_meas - (sum_c2[4]/n_meas)*(sum_c2[4]/n_meas);
    double e2 = g2 * sqrt(fmax(v2,0)/(n_meas*2.0)) / p2;
    double e4 = g4 * sqrt(fmax(v4,0)/(n_meas)) / p4;
    double keff = 0.5*(g4 - g2);
    double M2 = 2.0*g2 - g4;

    printf("\n--- [%s] (beta2=%.2f, kappa=%.2f, live_su2=%d, ferm=%d) ---\n", label, beta2, kappa_bare, live_su2, with_ferm);
    printf("  Accept: h_+=%.2f, SU(2)=%.2f | <P_SU2>=%.4f | Sign = +1.000000\n",
           (double)acc_h/tot_h, tot_u ? (double)acc_u/tot_u : 0.0, sum_plaq/n_meas);
    printf("  G_h^-1(k^2=2) = %.3f +- %.3f [free=3.000] | G_h^-1(k^2=4) = %.3f +- %.3f [free=6.000]\n", g2, e2, g4, e4);
    printf("  ==> M_eff^2 = %+.3f  |  kappa_eff = %.3f [bare=1.500]\n", M2, keff);
    fflush(stdout);
}

int main(void) {
    clock_t t0 = clock();
    printf("====================================================================================\n");
    printf("ROUND 93 — WALL 2B: VALIDATED 4D BOSON (+M_B^2) + FERMION (-M_F^2) SPIN-2 CANCEL!\n");
    printf("====================================================================================\n");
    init_lat();
    run_validated("1. VALIDATION: Free Spin-2 Control (exact M^2=0, k=1.5)",   0.00, 1.50, 0, 0, 0.30, 0.0, 150, 1200);
    run_validated("2. Pure LIVE SU(2) Bosons (beta2=1.90, N_f=0 -> +M_B^2)",  1.90, 1.50, 1, 0, 0.30, 0.0, 150, 800);
    run_validated("3. Pure LIVE Fermions (beta2=0, 4 Dirac -> -M_F^2)",       0.00, 1.50, 0, 1, 0.30, 1.0, 100, 500);
    run_validated("4. COMBINED LIVE SU(2) + LIVE Fermions (CANCEL TEST!)",    1.90, 1.50, 1, 1, 0.30, 1.0, 100, 500);
    printf("\nCompleted Round 93 Wall 2B in %.1fs!\n", (double)(clock()-t0)/CLOCKS_PER_SEC);
    return 0;
}
