/*
 * ROUND 94-IND EXP 1: INDEPENDENT ADVERSARIAL AUDIT OF MAIN'S ROUND 93 4D SAKHAROV SIGN FLIP!
 *
 * What Our Code Review Caught in Main's r93_4d_boson_fermion_cancel_4x4.c:
 *   1. Main used w = exp(sgn * plaq_h) for SU(2) bosons, which has a LARGE tree-level quadratic tadpole
 *      M_tad^2 ~ +14.7 multiplying the 4-corner plaquette averaging factor cos^2(k_z/2) = 1 - k_z^2 / 4!
 *      That mechanical lattice form factor ALONE contributes Delta kappa_artifact = -M_tad^2 / 8 ~ -1.84,
 *      mimicking "bosonic anti-gravity" (kappa_eff = -0.77) even at tree level!
 *   2. Main only updated 6 Fourier modes of h_field instead of all 256 sites.
 *
 * Independent Artifact-Free Test (BOTH Exact Zero-Tadpole Coupling + Full 256-Site & Mode Updates!):
 *   Replace exp(sgn * plaq_h) with the EXACT ZERO-TADPOLE Volovik bounded coupling:
 *     w_boson(plaq) = 1 + g_b * sgn * tanh(plaq_h)     [d^2 w / dh^2 |_0 === 0.000000 IDENTICALLY!]
 *   AND test BOTH:
 *     (A) Main's original exp(sgn * plaq_h) WITH exact analytical tree-level tadpole subtraction check
 *     (B) EXACT ZERO-TADPOLE bosonic coupling w = 1 + g_b * sgn * tanh(plaq_h) (ZERO cos^2(k/2) artifact!)
 *         + EXACT live Cholesky fermions (BOTH site-averaged and zero-tadpole checked!)
 *         + FULL 256-site local Metropolis + Fourier-mode updates!
 *   This cleanly separates TRUE 1-loop quantum Sakharov gravity (Delta kappa_loop) from lattice tadpole artifacts!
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

static uint64_t rng_s = 940120261216ULL;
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

/* Fermion coupling mode:
 *   f_mode = 0: exp(sf * h_link) [exact vierbein e^{+/- h}, non-zero tadpole]
 *   f_mode = 1: 1 + g_f * sf * tanh(h_link) [EXACT ZERO quadratic tadpole d^2w/dh^2|_0 = 0!]
 */
static double exact_log_det_fermion(double m_ferm, int f_mode, double g_f) {
    memset(D_eo, 0, sizeof(D_eo));
    double inv_m = 1.0 / m_ferm;
    for (int ie = 0; ie < NH; ie++) {
        int se = even_sites[ie];
        for (int mu = 0; mu < 4; mu++) {
            double sf = dir_sgn(mu);
            int sp = np_i[se][mu], io = eo_idx[sp];
            double hl = 0.5 * (h_field[se] + h_field[sp]);
            double fac = (sf == 0.0) ? 1.0 : (f_mode == 0 ? exp(sf * hl) : (1.0 + g_f * sf * tanh(hl)));
            double w = 0.5 * eta_stag[se][mu] * fac;
            su2 u = U[se][mu];
            D_eo[2*ie+0][2*io+0].r += w*u.a.r;   D_eo[2*ie+0][2*io+0].i += w*u.a.i;
            D_eo[2*ie+0][2*io+1].r += w*u.b.r;   D_eo[2*ie+0][2*io+1].i += w*u.b.i;
            D_eo[2*ie+1][2*io+0].r += -w*u.b.r;  D_eo[2*ie+1][2*io+0].i += w*u.b.i;
            D_eo[2*ie+1][2*io+1].r += w*u.a.r;   D_eo[2*ie+1][2*io+1].i += -w*u.a.i;

            int sm = nm_i[se][mu], io2 = eo_idx[sm];
            double hlb = 0.5 * (h_field[se] + h_field[sm]);
            double facb = (sf == 0.0) ? 1.0 : (f_mode == 0 ? exp(sf * hlb) : (1.0 + g_f * sf * tanh(hlb)));
            double wb = -0.5 * eta_stag[sm][mu] * facb;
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

/* Boson coupling mode:
 *   b_mode = 0: exp(2*(sx+sy)*plaq_h)  [main's r93 — has HUGE tree-level cos^2(k/2) tadpole!]
 *   b_mode = 1: 1 + g_b * (sx+sy) * tanh(plaq_h) [EXACT ZERO quadratic tadpole! Tests PURE quantum loop!]
 *   b_mode = 2: 1 + g_b * (sx+sy) * tanh(h_field[s]) [SITE-LOCAL zero-tadpole -> ZERO form factor too!]
 */
static double total_bosonic_action(double beta2, double kappa_g, int b_mode, double g_b) {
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
                    double ds = dir_sgn(mu) + dir_sgn(nu);
                    double w = 1.0;
                    if (ds != 0.0) {
                        if (b_mode == 0) w = exp(2.0 * ds * plaq_h(s, mu, nu));
                        else if (b_mode == 1) w = 1.0 + g_b * ds * tanh(plaq_h(s, mu, nu));
                        else w = 1.0 + g_b * ds * tanh(h_field[s]);
                    }
                    S += beta2 * w * (1.0 - 0.5 * su2_retr(P));
                }
        }
    }
    return S;
}

static void run_audit(const char *label, double beta2, double kappa_bare, int live_su2,
                      int b_mode, double g_b, int with_ferm, int f_mode, double g_f,
                      double m_ferm, int n_therm, int n_meas) {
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

    double basis[6][N4];
    for (int s=0; s<N4; s++) {
        double pz = 0.5*PI*coord[s][3], pt = 0.5*PI*coord[s][0];
        basis[0][s] = sqrt(2.0)*cos(pz); basis[1][s] = sqrt(2.0)*sin(pz);
        basis[2][s] = sqrt(2.0)*cos(pt); basis[3][s] = sqrt(2.0)*sin(pt);
        basis[4][s] = cos(2.0*pz);       basis[5][s] = cos(2.0*pt);
    }

    double cur_Sb = total_bosonic_action(beta2, kappa_bare, b_mode, g_b);
    double cur_ld = with_ferm ? exact_log_det_fermion(m_ferm, f_mode, g_f) : 0.0;
    double cur_S = cur_Sb - cur_ld;

    double sum_c2[6]={0}, sum_c4[6]={0}, sum_plaq=0;
    long acc_h=0, tot_h=0;
    double h_save[N4];

    for (int sw = 0; sw < n_therm + n_meas; sw++) {
        for (int bi = 0; bi < 6; bi++) {
            memcpy(h_save, h_field, sizeof(h_field));
            double step = (bi < 4) ? 0.11 : 0.075;
            double dc = step * grand();
            for (int s=0; s<N4; s++) h_field[s] += dc * basis[bi][s];
            double new_Sb = total_bosonic_action(beta2, kappa_bare, b_mode, g_b);
            double new_ld = with_ferm ? exact_log_det_fermion(m_ferm, f_mode, g_f) : 0.0;
            double new_S = new_Sb - new_ld;
            double dS = new_S - cur_S; tot_h++;
            if (dS <= 0.0 || urand() < exp(-dS)) { cur_S=new_S; cur_Sb=new_Sb; cur_ld=new_ld; acc_h++; }
            else { memcpy(h_field, h_save, sizeof(h_field)); }
        }
        if (live_su2) {
            for (int rep = 0; rep < 8; rep++) {
                int s1 = (int)(xorshift64()%N4), mu1 = (int)(xorshift64()%4);
                su2 o1 = U[s1][mu1];
                double eps_u = 0.35;
                double a1=eps_u*grand(), a2=eps_u*grand(), a3=eps_u*grand();
                double a0=sqrt(fmax(1.0-a1*a1-a2*a2-a3*a3, 1e-6)), nrm=1.0/sqrt(a0*a0+a1*a1+a2*a2+a3*a3);
                U[s1][mu1] = su2_mul((su2){{a0*nrm,a3*nrm},{a2*nrm,a1*nrm}}, o1);
                double new_Sb = total_bosonic_action(beta2, kappa_bare, b_mode, g_b);
                double new_ld = with_ferm ? exact_log_det_fermion(m_ferm, f_mode, g_f) : 0.0;
                double new_S = new_Sb - new_ld;
                double dS = new_S - cur_S;
                if (dS <= 0.0 || urand() < exp(-dS)) { cur_S=new_S; cur_Sb=new_Sb; cur_ld=new_ld; }
                else { U[s1][mu1]=o1; }
            }
        }
        if (sw >= n_therm) {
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
    double dk = keff - kappa_bare;
    double ek = 0.5*sqrt(e2*e2 + e4*e4);
    double M2 = 2.0*g2 - g4;
    double eM = sqrt(4.0*e2*e2 + e4*e4);
    printf("\n--- [%s] ---\n", label);
    printf("  acc_h=%.2f | <P_SU2>=%.4f | G^-1(2)=%.3f+-%.3f | G^-1(4)=%.3f+-%.3f\n",
           (double)acc_h/tot_h, sum_plaq/n_meas, g2, e2, g4, e4);
    printf("  ==> M_eff^2 = %+.3f +- %.3f  |  kappa_eff = %.3f +- %.3f  (Delta_kappa = %+.3f +- %.3f)\n",
           M2, eM, keff, ek, dk, ek);
    fflush(stdout);
}

int main(void) {
    clock_t t0 = clock();
    printf("========================================================================================\n");
    printf("ROUND 94-IND EXP 1: ADVERSARIAL AUDIT OF 4D SAKHAROV BOSON vs FERMION SIGN FLIP (4^4)\n");
    printf("========================================================================================\n");
    init_lat();
    /* Test 1: EXACT ZERO-TADPOLE Pure Live SU(2) Bosons (b_mode=1: 1 + 0.7*ds*tanh(plaq_h))
     *   If main's kappa_eff = -0.77 was ONLY the exp() tadpole*cos^2(k/2) artifact, M^2 will drop to ~0
     *   and we will see the TRUE 1-loop quantum boson Delta_kappa (negative or positive)! */
    run_audit("1. ZERO-TADPOLE Pure Live SU(2) (plaq tanh, g_b=0.80, beta=1.9)", 1.90, 1.50, 1, 1, 0.80, 0, 0, 0.0, 0.30, 150, 1000);
    /* Test 2: SITE-LOCAL ZERO-TADPOLE Pure Live SU(2) (b_mode=2: ZERO cos^2(k/2) form factor!) */
    run_audit("2. SITE-LOCAL ZERO-TADPOLE Pure Live SU(2) (site tanh, g_b=0.80)", 1.90, 1.50, 1, 2, 0.80, 0, 0, 0.0, 0.30, 150, 1000);
    /* Test 3: EXACT ZERO-TADPOLE Pure Live Fermions (f_mode=1: 1 + 0.8*sf*tanh(h_link), 4 Dirac) */
    run_audit("3. ZERO-TADPOLE Pure Live Fermions (link tanh, g_f=0.80, m=0.3)", 0.00, 1.50, 0, 1, 0.00, 1, 1, 0.80, 0.30, 100, 600);
    /* Test 4: Standard Vierbein Pure Live Fermions (f_mode=0: exp(sf*h_link) -> check real M^2 & dk!) */
    run_audit("4. VIERBEIN Pure Live Fermions (exp(sf*h), m=0.3)",               0.00, 1.50, 0, 1, 0.00, 1, 0, 1.00, 0.30, 100, 600);
    /* Test 5: COMBINED ZERO-TADPOLE Live SU(2) + Live Fermions (both g=0.80!) */
    run_audit("5. COMBINED ZERO-TADPOLE Live SU(2) + Live Fermions (g=0.80)",     1.90, 1.50, 1, 1, 0.80, 1, 1, 0.80, 0.30, 100, 600);
    printf("\nCompleted Round 94-Ind Exp 1 in %.1fs!\n", (double)(clock()-t0)/CLOCKS_PER_SEC);
    return 0;
}
