// Paper 4 v1.1.0 Upgrade: Production 4D Continuous Emergent SU(3) Yang-Mills on L=8^4 (16,384 links)
// Extracts <P>, chi(2,2), chi(3,3), and chi(4,4) across beta = 5.0..6.2 with 6-block Jackknife errors.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>

typedef struct { double re, im; } cpx;
typedef struct { cpx m[3][3]; } su3;
typedef struct { uint64_t s; } rng_t;

static inline uint64_t rnext(rng_t *r) { uint64_t x = r->s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; r->s = x; return x; }
static inline double rand_u(rng_t *r) { return (rnext(r) >> 11) * (1.0 / 9007199254740992.0); }
static inline cpx cmul(cpx a, cpx b) { return (cpx){a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re}; }
static inline cpx cadd(cpx a, cpx b) { return (cpx){a.re + b.re, a.im + b.im}; }
static inline cpx cconj(cpx a) { return (cpx){a.re, -a.im}; }
static inline su3 su3_id(void) { su3 r = {{{{0,0}}}}; r.m[0][0].re = r.m[1][1].re = r.m[2][2].re = 1.0; return r; }
static inline su3 su3_mul(su3 a, su3 b) {
    su3 c;
    for (int i=0;i<3;i++) for (int j=0;j<3;j++) {
        double re=0, im=0;
        for (int k=0;k<3;k++) { re+=a.m[i][k].re*b.m[k][j].re-a.m[i][k].im*b.m[k][j].im; im+=a.m[i][k].re*b.m[k][j].im+a.m[i][k].im*b.m[k][j].re; }
        c.m[i][j] = (cpx){re, im};
    }
    return c;
}
static inline su3 su3_dag(su3 a) { su3 c; for (int i=0;i<3;i++) for (int j=0;j<3;j++) c.m[i][j]=cconj(a.m[j][i]); return c; }
static inline su3 su3_add(su3 a, su3 b) { su3 c; for (int i=0;i<3;i++) for (int j=0;j<3;j++) c.m[i][j]=cadd(a.m[i][j],b.m[i][j]); return c; }
static inline double su3_retr(su3 a) { return a.m[0][0].re + a.m[1][1].re + a.m[2][2].re; }
static inline su3 su3_proj(su3 a) {
    double n0 = 0; for (int j=0;j<3;j++) n0+=a.m[0][j].re*a.m[0][j].re+a.m[0][j].im*a.m[0][j].im;
    n0 = 1.0/sqrt(n0); for (int j=0;j<3;j++) { a.m[0][j].re*=n0; a.m[0][j].im*=n0; }
    cpx dot = {0,0}; for (int j=0;j<3;j++) dot=cadd(dot, cmul(cconj(a.m[0][j]), a.m[1][j]));
    for (int j=0;j<3;j++) { cpx sb=cmul(dot, a.m[0][j]); a.m[1][j].re-=sb.re; a.m[1][j].im-=sb.im; }
    double n1 = 0; for (int j=0;j<3;j++) n1+=a.m[1][j].re*a.m[1][j].re+a.m[1][j].im*a.m[1][j].im;
    n1 = 1.0/sqrt(n1); for (int j=0;j<3;j++) { a.m[1][j].re*=n1; a.m[1][j].im*=n1; }
    for (int j=0;j<3;j++) {
        int j1=(j+1)%3, j2=(j+2)%3;
        cpx p1=cmul(a.m[0][j1],a.m[1][j2]), p2=cmul(a.m[0][j2],a.m[1][j1]);
        a.m[2][j]=cconj((cpx){p1.re-p2.re, p1.im-p2.im});
    }
    return a;
}
static inline void kp_su2(double a, double q[4], rng_t *rng) {
    double x0;
    if (a < 1e-9) { x0 = 2.0*rand_u(rng) - 1.0; }
    else {
        while (1) {
            double r1=fmax(1e-15,rand_u(rng)), r2=fmax(1e-15,rand_u(rng)), r3=fmax(1e-15,rand_u(rng)), r4=rand_u(rng);
            double lam2 = -(log(r1) + cos(2.0*M_PI*r2)*cos(2.0*M_PI*r2)*log(r3)) / (2.0*a);
            if (lam2 > 1.0) continue;
            if (r4*r4 <= 1.0 - lam2) { x0 = 1.0 - 2.0*lam2; break; }
        }
    }
    double rad = sqrt(fmax(0.0, 1.0 - x0*x0)), cz = 2.0*rand_u(rng) - 1.0;
    double sz = sqrt(fmax(0.0, 1.0 - cz*cz)), phi = 2.0*M_PI*rand_u(rng);
    q[0]=x0; q[1]=rad*sz*cos(phi); q[2]=rad*sz*sin(phi); q[3]=rad*cz;
}

#define L 8
#define N4 (L*L*L*L)
static int np[N4][4], nm[N4][4];
void init_lat(void) {
    for (int x=0;x<L;x++) for (int y=0;y<L;y++) for (int z=0;z<L;z++) for (int t=0;t<L;t++) {
        int s = (((x*L+y)*L+z)*L+t); int c[4]={x,y,z,t};
        for (int mu=0;mu<4;mu++) {
            int cp[4]={x,y,z,t}, cm[4]={x,y,z,t};
            cp[mu]=(c[mu]+1)%L; cm[mu]=(c[mu]+L-1)%L;
            np[s][mu]=(((cp[0]*L+cp[1])*L+cp[2])*L+cp[3]);
            nm[s][mu]=(((cm[0]*L+cm[1])*L+cm[2])*L+cm[3]);
        }
    }
}

static void sweep_one(su3 (*U)[4], double beta, rng_t *rng) {
    int pairs[3][2] = {{0,1},{0,2},{1,2}};
    for (int s=0;s<N4;s++) for (int mu=0;mu<4;mu++) {
        su3 V = {{{{0,0}}}}; int sp = np[s][mu];
        for (int nu=0;nu<4;nu++) if (nu!=mu) {
            V = su3_add(V, su3_mul(U[sp][nu], su3_mul(su3_dag(U[np[s][nu]][mu]), su3_dag(U[s][nu]))));
            int sm = nm[s][nu];
            V = su3_add(V, su3_mul(su3_dag(U[nm[sp][nu]][nu]), su3_mul(su3_dag(U[sm][mu]), U[sm][nu])));
        }
        su3 uc = U[s][mu];
        for (int sub=0;sub<3;sub++) {
            int p=pairs[sub][0], q=pairs[sub][1]; su3 W = su3_mul(uc, V);
            cpx a=W.m[p][p], b=W.m[p][q], c=W.m[q][p], d=W.m[q][q];
            double w0=0.5*(a.re+d.re), w3=0.5*(a.im-d.im), w2=0.5*(b.re-c.re), w1=0.5*(b.im+c.im);
            double kn = sqrt(w0*w0+w1*w1+w2*w2+w3*w3);
            if (kn < 1e-12) continue;
            double x[4]; kp_su2((2.0*beta/3.0)*kn, x, rng);
            double v0=w0/kn, v1=-w1/kn, v2=-w2/kn, v3=-w3/kn;
            double r0=x[0]*v0-x[1]*v1-x[2]*v2-x[3]*v3, r1=x[0]*v1+x[1]*v0+x[2]*v3-x[3]*v2;
            double r2=x[0]*v2-x[1]*v3+x[2]*v0+x[3]*v1, r3=x[0]*v3+x[1]*v2-x[2]*v1+x[3]*v0;
            cpx R00={r0,r3}, R01={r2,r1}, R10={-r2,r1}, R11={r0,-r3};
            for (int j=0;j<3;j++) {
                cpx up=uc.m[p][j], uq=uc.m[q][j];
                uc.m[p][j]=cadd(cmul(R00,up),cmul(R01,uq));
                uc.m[q][j]=cadd(cmul(R10,up),cmul(R11,uq));
            }
        }
        U[s][mu] = su3_proj(uc);
    }
}

static double wloop(su3 (*U)[4], int s, int mu, int nu, int R, int T) {
    su3 g = su3_id(); int cur = s;
    for (int i=0;i<R;i++) { g=su3_mul(g,U[cur][mu]); cur=np[cur][mu]; }
    for (int i=0;i<T;i++) { g=su3_mul(g,U[cur][nu]); cur=np[cur][nu]; }
    for (int i=0;i<R;i++) { cur=nm[cur][mu]; g=su3_mul(g,su3_dag(U[cur][mu])); }
    for (int i=0;i<T;i++) { cur=nm[cur][nu]; g=su3_mul(g,su3_dag(U[cur][nu])); }
    return su3_retr(g) / 3.0;
}

typedef struct { double beta, P, P_se, c22, c22_se, c33, c33_se, c44, c44_se; } row_t;

int main(void) {
    init_lat();
    double betas[] = {5.0, 5.4, 5.6, 5.8, 6.0, 6.2};
    int nb = 6;
    row_t rows[6];
    #pragma omp parallel for schedule(dynamic) num_threads(6)
    for (int ib = 0; ib < nb; ib++) {
        double b = betas[ib];
        su3 (*U)[4] = (su3 (*)[4])malloc(N4 * 4 * sizeof(su3));
        rng_t rng = {7777771ULL * (ib + 1) + 27182818ULL};
        for (int s=0;s<N4;s++) for (int mu=0;mu<4;mu++) U[s][mu] = su3_id();
        for (int i=0;i<4;i++) sweep_one(U, 0.0, &rng);
        for (int i=0;i<110;i++) sweep_one(U, b, &rng);
        int n_blk = 6, per_blk = 25;
        double bP[6]={0}, bw11[6]={0}, bw12[6]={0}, bw22[6]={0}, bw23[6]={0}, bw33[6]={0}, bw34[6]={0}, bw44[6]={0};
        for (int blk = 0; blk < n_blk; blk++) {
            double ca=0, cs=0;
            for (int m = 0; m < per_blk; m++) {
                sweep_one(U, b, &rng);
                for (int s=0;s<N4;s++) {
                    int sub = ((s & 3) == 0);
                    for (int mu=0;mu<4;mu++) for (int nu=mu+1;nu<4;nu++) {
                        double p1 = wloop(U,s,mu,nu,1,1);
                        bP[blk] += p1; bw11[blk] += p1; ca += 1.0;
                        if (sub) {
                            bw12[blk] += 0.5*(wloop(U,s,mu,nu,1,2)+wloop(U,s,mu,nu,2,1));
                            bw22[blk] += wloop(U,s,mu,nu,2,2);
                            bw23[blk] += 0.5*(wloop(U,s,mu,nu,2,3)+wloop(U,s,mu,nu,3,2));
                            bw33[blk] += wloop(U,s,mu,nu,3,3);
                            bw34[blk] += 0.5*(wloop(U,s,mu,nu,3,4)+wloop(U,s,mu,nu,4,3));
                            bw44[blk] += wloop(U,s,mu,nu,4,4);
                            cs += 1.0;
                        }
                    }
                }
            }
            bP[blk]/=ca; bw11[blk]/=ca; bw12[blk]/=cs; bw22[blk]/=cs; bw23[blk]/=cs; bw33[blk]/=cs; bw34[blk]/=cs; bw44[blk]/=cs;
        }
        double mP=0, sP=0;
        for (int k=0;k<n_blk;k++) mP += bP[k]; mP /= n_blk;
        for (int k=0;k<n_blk;k++) sP += (bP[k]-mP)*(bP[k]-mP); sP = sqrt(sP/(n_blk*(n_blk-1)));
        double j22[6], j33[6], j44[6]; int ok22=1, ok33=1, ok44=1;
        for (int k=0;k<n_blk;k++) {
            double w11=0,w12=0,w22=0,w23=0,w33=0,w34=0,w44=0;
            for (int j=0;j<n_blk;j++) if (j!=k) { w11+=bw11[j]; w12+=bw12[j]; w22+=bw22[j]; w23+=bw23[j]; w33+=bw33[j]; w34+=bw34[j]; w44+=bw44[j]; }
            w11/=(n_blk-1); w12/=(n_blk-1); w22/=(n_blk-1); w23/=(n_blk-1); w33/=(n_blk-1); w34/=(n_blk-1); w44/=(n_blk-1);
            if (w22>1e-6 && w11>1e-6 && w12>1e-6) j22[k] = -log((w22*w11)/(w12*w12)); else ok22=0;
            if (w33>1e-6 && w22>1e-6 && w23>1e-6) j33[k] = -log((w33*w22)/(w23*w23)); else ok33=0;
            if (w44>1e-6 && w33>1e-6 && w34>1e-6) j44[k] = -log((w44*w33)/(w34*w34)); else ok44=0;
        }
        #define JK(OK, ARR, M, S) do { if (OK) { (M)=0; for(int k=0;k<n_blk;k++) (M)+=(ARR)[k]; (M)/=n_blk; double v=0; for(int k=0;k<n_blk;k++) v+=((ARR)[k]-(M))*((ARR)[k]-(M)); (S)=sqrt(v*(n_blk-1.0)/n_blk); } else { (M)=NAN; (S)=NAN; } } while(0)
        double m22,s22,m33,s33,m44,s44;
        JK(ok22,j22,m22,s22); JK(ok33,j33,m33,s33); JK(ok44,j44,m44,s44);
        rows[ib] = (row_t){b, mP, sP, m22, s22, m33, s33, m44, s44};
        free(U);
    }
    printf("beta,P,P_se,chi22,chi22_se,chi33,chi33_se,chi44,chi44_se\n");
    for (int ib=0;ib<nb;ib++)
        printf("%.2f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n",
               rows[ib].beta, rows[ib].P, rows[ib].P_se, rows[ib].c22, rows[ib].c22_se, rows[ib].c33, rows[ib].c33_se, rows[ib].c44, rows[ib].c44_se);
    return 0;
}
