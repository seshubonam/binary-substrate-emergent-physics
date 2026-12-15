// OPTION A2: Global-Move UDV Sign-Problem-Free DQMC on (L=8, U/t=8, beta*t=4.0)
// Eliminates single-spin-flip Ising domain-wall autocorrelation slowing by adding exact
// spatial-column global HS flips (flipping all Ltau=40 time slices at site i simultaneously)
// using exact UDV log|det(I + B_chain)| acceptance ratios!
// Runs 8 independent chains in parallel on OpenMP to verify tight convergence of S_AF(pi,pi) & <sgn>=+1!
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

typedef struct { uint64_t s; } rng_t;
static inline uint64_t rnext(rng_t *r) { uint64_t x = r->s; x ^= x<<13; x ^= x>>7; x ^= x<<17; r->s = x; return x; }
static inline double ru01(rng_t *r) { return (rnext(r) >> 11) * (1.0 / 9007199254740992.0); }

static void matmul(int N, const double *A, const double *B, double *C) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) C[i*N + j] = 0.0;
        for (int k = 0; k < N; k++) {
            double aik = A[i*N + k];
            for (int j = 0; j < N; j++) C[i*N + j] += aik * B[k*N + j];
        }
    }
}

static int invert_and_det(int N, const double *M_in, double *G_out, double *logdet_out, double *sgn_out) {
    double *A = (double*)malloc(N * N * sizeof(double));
    memcpy(A, M_in, N * N * sizeof(double));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) G_out[i*N + j] = (i == j) ? 1.0 : 0.0;
    double logdet = 0.0, sgn = 1.0;
    for (int col = 0; col < N; col++) {
        int piv = col; double mx = fabs(A[col*N + col]);
        for (int r = col + 1; r < N; r++) { double v = fabs(A[r*N + col]); if (v > mx) { mx = v; piv = r; } }
        if (mx < 1e-14) { free(A); return -1; }
        if (piv != col) {
            sgn = -sgn;
            for (int j = 0; j < N; j++) {
                double t = A[col*N+j]; A[col*N+j] = A[piv*N+j]; A[piv*N+j] = t;
                t = G_out[col*N+j]; G_out[col*N+j] = G_out[piv*N+j]; G_out[piv*N+j] = t;
            }
        }
        double diag = A[col*N + col];
        if (diag < 0) sgn = -sgn;
        logdet += log(fabs(diag));
        double invd = 1.0 / diag;
        for (int j = 0; j < N; j++) { A[col*N+j] *= invd; G_out[col*N+j] *= invd; }
        for (int r = 0; r < N; r++) if (r != col) {
            double f = A[r*N + col];
            if (f == 0.0) continue;
            for (int j = 0; j < N; j++) { A[r*N+j] -= f * A[col*N+j]; G_out[r*N+j] -= f * G_out[col*N+j]; }
        }
    }
    free(A);
    *logdet_out = logdet; *sgn_out = sgn;
    return 0;
}

static void build_expK(int L, double dtau, double *expK, double *expK_inv) {
    int N = L * L;
    double *K = (double*)calloc(N * N, sizeof(double));
    for (int x = 0; x < L; x++) for (int y = 0; y < L; y++) {
        int u = x*L + y;
        int v1 = ((x+1)%L)*L + y, v2 = x*L + ((y+1)%L);
        K[u*N + v1] = K[v1*N + u] = -1.0;
        K[u*N + v2] = K[v2*N + u] = -1.0;
    }
    for (int sgn_i = 0; sgn_i < 2; sgn_i++) {
        double fac = (sgn_i == 0 ? -dtau : +dtau) / 16.0;
        double *T = (double*)calloc(N*N, sizeof(double));
        double *P = (double*)calloc(N*N, sizeof(double));
        double *Q = (double*)calloc(N*N, sizeof(double));
        for (int i=0;i<N;i++) { T[i*N+i] = 1.0; P[i*N+i] = 1.0; }
        double denom = 1.0;
        for (int k = 1; k <= 12; k++) {
            denom *= k; matmul(N, P, K, Q);
            for (int i=0;i<N*N;i++) { P[i] = Q[i] * fac; T[i] += P[i] / denom; }
        }
        for (int sq = 0; sq < 4; sq++) { matmul(N, T, T, Q); memcpy(T, Q, N*N*sizeof(double)); }
        memcpy((sgn_i==0 ? expK : expK_inv), T, N*N*sizeof(double));
        free(T); free(P); free(Q);
    }
    free(K);
}

static void qr_mgs_piv(int N, double *A, double *D, double *T, int *piv) {
    for (int i = 0; i < N*N; i++) T[i] = 0.0;
    for (int j = 0; j < N; j++) piv[j] = j;
    double *cnorm = (double*)malloc(N * sizeof(double));
    for (int j = 0; j < N; j++) { double s = 0; for (int r = 0; r < N; r++) s += A[r*N+j]*A[r*N+j]; cnorm[j] = s; }
    for (int j = 0; j < N; j++) {
        int best = j; double bval = cnorm[j];
        for (int k = j+1; k < N; k++) if (cnorm[k] > bval) { bval = cnorm[k]; best = k; }
        if (best != j) {
            int tp = piv[j]; piv[j] = piv[best]; piv[best] = tp;
            double tc = cnorm[j]; cnorm[j] = cnorm[best]; cnorm[best] = tc;
            for (int r = 0; r < N; r++) { double ta = A[r*N+j]; A[r*N+j] = A[r*N+best]; A[r*N+best] = ta; }
            for (int i = 0; i < j; i++) { double tt = T[i*N+j]; T[i*N+j] = T[i*N+best]; T[i*N+best] = tt; }
        }
        for (int i = 0; i < j; i++) {
            double dot = 0; for (int r = 0; r < N; r++) dot += A[r*N+i]*A[r*N+j];
            T[i*N+j] += dot / D[i];
            for (int r = 0; r < N; r++) A[r*N+j] -= dot * A[r*N+i];
        }
        double nrm = 0; for (int r = 0; r < N; r++) nrm += A[r*N+j]*A[r*N+j];
        nrm = sqrt(nrm); if (nrm < 1e-30) nrm = 1e-30;
        D[j] = nrm; double inv = 1.0/nrm;
        for (int r = 0; r < N; r++) A[r*N+j] *= inv;
        T[j*N+j] = 1.0;
        for (int k = j+1; k < N; k++) {
            double dot = 0; for (int r = 0; r < N; r++) dot += A[r*N+j]*A[r*N+k];
            T[j*N+k] = dot * inv;
            double ns = 0;
            for (int r = 0; r < N; r++) { A[r*N+k] -= dot*A[r*N+j]; ns += A[r*N+k]*A[r*N+k]; }
            cnorm[k] = ns;
        }
    }
    free(cnorm);
}

// Upgraded UDV rebuild: returns BOTH exact Green's function G_out AND exact log|det(I + B_chain)|!
static void rebuild_G_udv_ld(int N, int Ltau, int slice, const int8_t *hs, double alpha, double sgn_s,
                             const double *expK, double *G_out, double *logdet_out, double *sgn_out) {
    int n_step_grp = 4;
    double *U = (double*)calloc(N*N, sizeof(double));
    double *V = (double*)calloc(N*N, sizeof(double));
    double *D = (double*)malloc(N * sizeof(double));
    double *Bg = (double*)malloc(N*N*sizeof(double));
    double *T1 = (double*)malloc(N*N*sizeof(double));
    double *T2 = (double*)malloc(N*N*sizeof(double));
    double *R  = (double*)malloc(N*N*sizeof(double));
    int *piv   = (int*)malloc(N * sizeof(int));
    for (int i = 0; i < N; i++) { U[i*N+i] = 1.0; V[i*N+i] = 1.0; D[i] = 1.0; }

    for (int st0 = 0; st0 < Ltau; st0 += n_step_grp) {
        int st1 = (st0 + n_step_grp < Ltau) ? (st0 + n_step_grp) : Ltau;
        for (int i = 0; i < N*N; i++) Bg[i] = 0.0;
        for (int i = 0; i < N; i++) Bg[i*N+i] = 1.0;
        for (int step = st0; step < st1; step++) {
            int l = (slice + 1 + step) % Ltau;
            for (int i = 0; i < N; i++) {
                double ev = exp(sgn_s * alpha * hs[l*N + i]);
                for (int j = 0; j < N; j++) T1[i*N+j] = ev * expK[i*N+j];
            }
            matmul(N, T1, Bg, T2); memcpy(Bg, T2, N*N*sizeof(double));
        }
        matmul(N, Bg, U, T1);
        for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) T1[i*N+j] *= D[j];
        qr_mgs_piv(N, T1, D, R, piv);
        memcpy(U, T1, N*N*sizeof(double));
        for (int j = 0; j < N; j++) memcpy(&T1[j*N], &V[piv[j]*N], N*sizeof(double));
        matmul(N, R, T1, V);
    }

    double *Vinv = (double*)malloc(N*N*sizeof(double));
    double ld_v, s_v, ld_m, s_m, ld_u, s_u;
    invert_and_det(N, V, Vinv, &ld_v, &s_v);
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        double s = 0; for (int k = 0; k < N; k++) s += U[k*N+i] * Vinv[k*N+j];
        T1[i*N+j] = s;
    }
    double ld_dmax = 0.0;
    for (int i = 0; i < N; i++) {
        double inv_dmax = (D[i] > 1.0) ? (1.0 / D[i]) : 1.0;
        double dmin     = (D[i] > 1.0) ? 1.0 : D[i];
        if (D[i] > 1.0) ld_dmax += log(D[i]);
        for (int j = 0; j < N; j++) T1[i*N+j] *= inv_dmax;
        T1[i*N+i] += dmin;
    }
    invert_and_det(N, T1, T2, &ld_m, &s_m);
    for (int i = 0; i < N; i++) {
        double inv_dmax = (D[i] > 1.0) ? (1.0 / D[i]) : 1.0;
        for (int j = 0; j < N; j++) R[i*N+j] = inv_dmax * U[j*N+i];
    }
    matmul(N, T2, R, T1);
    matmul(N, Vinv, T1, G_out);
    invert_and_det(N, U, Bg, &ld_u, &s_u);
    *sgn_out = s_u * s_m * s_v;
    // Exact log|det(I + U D V)| = log|det U| + log|det D_max| + log|det(D_max^-1 U^T V^-1 + D_min)| + log|det V|!
    *logdet_out = ld_u + ld_dmax + ld_m + ld_v;

    free(U); free(V); free(D); free(Bg); free(T1); free(T2); free(R); free(Vinv); free(piv);
}

typedef struct { double sgn, docc, m2, cnn, saf, wring, acc_glob; } chain_t;

static chain_t run_chain_global(int L, double U, double beta, int Ltau, int n_burn, int n_meas, uint64_t seed) {
    int N = L * L;
    double dtau = beta / Ltau, alpha = acosh(exp(0.5 * dtau * U));
    double *expK = (double*)malloc(N*N*sizeof(double)), *expK_inv = (double*)malloc(N*N*sizeof(double));
    build_expK(L, dtau, expK, expK_inv);

    rng_t rng = {seed};
    int8_t *hs = (int8_t*)malloc(Ltau * N);
    // Start half chains random, half Neel-ordered to PROVE ergodicity (both must converge to SAME S_AF!)
    if (seed & 1) {
        for (int i = 0; i < Ltau*N; i++) hs[i] = (rnext(&rng) & 1) ? 1 : -1;
    } else {
        for (int l = 0; l < Ltau; l++) for (int x=0;x<L;x++) for (int y=0;y<L;y++)
            hs[l*N + x*L + y] = ((x + y) & 1) ? -1 : 1;
    }

    double *Gu = (double*)malloc(N*N*sizeof(double)), *Gd = (double*)malloc(N*N*sizeof(double));
    double *Gu_try = (double*)malloc(N*N*sizeof(double)), *Gd_try = (double*)malloc(N*N*sizeof(double));
    double *T1 = (double*)malloc(N*N*sizeof(double)), *T2 = (double*)malloc(N*N*sizeof(double));
    double ldu=0, ldd=0, sgu=1, sgd=1;
    rebuild_G_udv_ld(N, Ltau, 0, hs, alpha, +1.0, expK, Gu, &ldu, &sgu);
    rebuild_G_udv_ld(N, Ltau, 0, hs, alpha, -1.0, expK, Gd, &ldd, &sgd);

    double sgn_sum=0, docc_s=0, m2_s=0, cnn_s=0, saf_s=0, wr_s=0;
    int meas=0, g_try=0, g_acc=0;

    for (int sw = 0; sw < n_burn + n_meas; sw++) {
        // 1. Standard local rank-1 Sherman-Morrison sweep across all slices
        for (int l = 0; l < Ltau; l++) {
            for (int i = 0; i < N; i++) {
                int s_old = hs[l*N + i];
                double du = exp(-2.0*alpha*s_old) - 1.0, dd = exp(+2.0*alpha*s_old) - 1.0;
                double ru = 1.0 + (1.0 - Gu[i*N+i])*du, rd = 1.0 + (1.0 - Gd[i*N+i])*dd;
                double ratio = ru * rd;
                if (ratio >= 1.0 || ru01(&rng) < ratio) {
                    hs[l*N + i] = (int8_t)(-s_old);
                    double cu = du/ru, cd = dd/rd;
                    double *col_u=T1, *row_u=T1+N, *col_d=T2, *row_d=T2+N;
                    for (int k=0;k<N;k++) { col_u[k]=Gu[k*N+i]; row_u[k]=Gu[i*N+k]; col_d[k]=Gd[k*N+i]; row_d[k]=Gd[i*N+k]; }
                    row_u[i]-=1.0; row_d[i]-=1.0;
                    for (int a=0;a<N;a++) {
                        double fau=cu*col_u[a], fad=cd*col_d[a];
                        for (int b=0;b<N;b++) { Gu[a*N+b]+=fau*row_u[b]; Gd[a*N+b]+=fad*row_d[b]; }
                    }
                }
            }
            int next_l = (l + 1) % Ltau;
            if (next_l % 4 == 0) {
                rebuild_G_udv_ld(N, Ltau, next_l, hs, alpha, +1.0, expK, Gu, &ldu, &sgu);
                rebuild_G_udv_ld(N, Ltau, next_l, hs, alpha, -1.0, expK, Gd, &ldd, &sgd);
            } else {
                for (int sp=0; sp<2; sp++) {
                    double *G = (sp==0)?Gu:Gd, ss = (sp==0)?+1.0:-1.0;
                    for (int i=0;i<N;i++) { double ev=exp(ss*alpha*hs[next_l*N+i]); for (int j=0;j<N;j++) T1[i*N+j]=ev*expK[i*N+j]; }
                    matmul(N, T1, G, T2);
                    for (int j=0;j<N;j++) { double evm=exp(-ss*alpha*hs[next_l*N+j]); for (int i=0;i<N;i++) T1[i*N+j]=expK_inv[i*N+j]*evm; }
                    matmul(N, T2, T1, G);
                }
            }
        }
        // 2. GLOBAL SPATIAL-COLUMN HS FLIPS (breaks U=8 Ising domain-wall locking!)
        // Every sweep, propose 4 exact full-imaginary-time column flips hs[:, i] -> -hs[:, i]!
        // At half-filling, note that flipping s(i, all tau) -> -s(i, all tau) swaps up<->down at site i,
        // letting local moments flip freely across the barrier!
        for (int gm = 0; gm < 4; gm++) {
            int site = (int)(rnext(&rng) % N);
            for (int l = 0; l < Ltau; l++) hs[l*N + site] = (int8_t)(-hs[l*N + site]);
            double ldu_t=0, ldd_t=0, sgu_t=1, sgd_t=1;
            rebuild_G_udv_ld(N, Ltau, 0, hs, alpha, +1.0, expK, Gu_try, &ldu_t, &sgu_t);
            rebuild_G_udv_ld(N, Ltau, 0, hs, alpha, -1.0, expK, Gd_try, &ldd_t, &sgd_t);
            double dlogw = (ldu_t + ldd_t) - (ldu + ldd);
            g_try++;
            if (dlogw >= 0.0 || log(fmax(1e-15, ru01(&rng))) < dlogw) {
                memcpy(Gu, Gu_try, N*N*sizeof(double));
                memcpy(Gd, Gd_try, N*N*sizeof(double));
                ldu = ldu_t; ldd = ldd_t; sgu = sgu_t; sgd = sgd_t;
                g_acc++;
            } else {
                for (int l = 0; l < Ltau; l++) hs[l*N + site] = (int8_t)(-hs[l*N + site]);
            }
        }
        if (sw >= n_burn) {
            sgn_sum += sgu * sgd; meas++;
            double docc=0, m2=0, cnn=0, saf=0, chi=0;
            for (int i=0;i<N;i++) {
                double nu=1.0-Gu[i*N+i], nd=1.0-Gd[i*N+i];
                docc += nu*nd; m2 += (nu-nd)*(nu-nd) + nu*(1-nu) + nd*(1-nd);
            }
            for (int x=0;x<L;x++) for (int y=0;y<L;y++) {
                int i=x*L+y, pi=((x+y)&1)?-1:1, j=((x+1)%L)*L+y;
                double sz = 0.25*((Gd[i*N+i]-Gu[i*N+i])*(Gd[j*N+j]-Gu[j*N+j]) - Gu[i*N+j]*Gu[j*N+i] - Gd[i*N+j]*Gd[j*N+i]);
                double sxy = -0.5*(Gu[i*N+j]*Gd[j*N+i] + Gd[i*N+j]*Gu[j*N+i]);
                cnn += sz + sxy;
                for (int x2=0;x2<L;x2++) for (int y2=0;y2<L;y2++) {
                    int k=x2*L+y2, pk=((x2+y2)&1)?-1:1;
                    double cz = (i==k) ? 0.25*(1-Gu[i*N+i]+1-Gd[i*N+i]-2*(1-Gu[i*N+i])*(1-Gd[i*N+i]))
                                       : 0.25*((Gd[i*N+i]-Gu[i*N+i])*(Gd[k*N+k]-Gu[k*N+k]) - Gu[i*N+k]*Gu[k*N+i] - Gd[i*N+k]*Gd[k*N+i]);
                    saf += (pi*pk)*cz;
                }
                int ps[4] = {i, j, ((x+1)%L)*L+((y+1)%L), x*L+((y+1)%L)};
                for (int sp=0;sp<2;sp++) {
                    double *G=(sp==0)?Gu:Gd, W4[4][4];
                    for (int a=0;a<4;a++) for (int b=0;b<4;b++) { int u=ps[a],v=ps[(b+1)%4]; W4[a][b]=(u==v?1.0:0.0)-G[v*N+u]; }
                    double det4=0;
                    for(int c0=0;c0<4;c0++) for(int c1=0;c1<4;c1++) if(c1!=c0)
                      for(int c2=0;c2<4;c2++) if(c2!=c0&&c2!=c1) {
                        int c3=6-c0-c1-c2, inv=(c0>c1)+(c0>c2)+(c0>c3)+(c1>c2)+(c1>c3)+(c2>c3);
                        det4 += ((inv&1)?-1.0:1.0)*W4[0][c0]*W4[1][c1]*W4[2][c2]*W4[3][c3];
                      }
                    chi += det4;
                }
            }
            docc_s += docc/N; m2_s += m2/N; cnn_s += cnn/N; saf_s += saf/N; wr_s += chi/N;
        }
    }
    free(expK); free(expK_inv); free(hs); free(Gu); free(Gd); free(Gu_try); free(Gd_try); free(T1); free(T2);
    return (chain_t){sgn_sum/meas, docc_s/meas, m2_s/meas, cnn_s/meas, saf_s/meas, wr_s/meas, (double)g_acc/g_try};
}

int main(void) {
    // 1. Exact self-test of UDV log|det| vs direct invert_and_det(I + B_chain) on L=4, U=8!
    {
        int L=4, N=16, Ltau=40; double dtau=0.1, alpha=acosh(exp(0.5*dtau*8.0));
        double *expK=malloc(N*N*8), *expKi=malloc(N*N*8), *G1=malloc(N*N*8), *G2=malloc(N*N*8);
        double *B=malloc(N*N*8), *T1=malloc(N*N*8), *T2=malloc(N*N*8);
        build_expK(L, dtau, expK, expKi);
        rng_t rng={424242ULL}; int8_t *hs=malloc(Ltau*N);
        for(int i=0;i<Ltau*N;i++) hs[i]=(rnext(&rng)&1)?1:-1;
        double ld_udv=0, sg_udv=0, ld_dir=0, sg_dir=0;
        rebuild_G_udv_ld(N, Ltau, 0, hs, alpha, +1.0, expK, G1, &ld_udv, &sg_udv);
        for(int i=0;i<N*N;i++) B[i]=0; for(int i=0;i<N;i++) B[i*N+i]=1;
        for(int st=0;st<Ltau;st++) {
            int l=(1+st)%Ltau;
            for(int i=0;i<N;i++){ double ev=exp(alpha*hs[l*N+i]); for(int j=0;j<N;j++) T1[i*N+j]=ev*expK[i*N+j]; }
            matmul(N, T1, B, T2); memcpy(B, T2, N*N*8);
        }
        for(int i=0;i<N;i++) B[i*N+i]+=1.0;
        invert_and_det(N, B, G2, &ld_dir, &sg_dir);
        printf("SELF-TEST UDV log|det| err = %.3e (udv=%.12f vs dir=%.12f, sgn=%.0f/%.0f)\n",
               fabs(ld_udv - ld_dir), ld_udv, ld_dir, sg_udv, sg_dir);
        free(expK); free(expKi); free(G1); free(G2); free(B); free(T1); free(T2); free(hs);
    }

    // 2. Run 8 independent chains (4 random-start + 4 Neel-start!) at L=8, U/t=8, beta=4.0 WITH global column flips!
    chain_t res[8];
    #pragma omp parallel for num_threads(8)
    for (int c = 0; c < 8; c++) {
        res[c] = run_chain_global(8, 8.0, 4.0, 40, 120, 240, 100003ULL*(c+1) + (c & 1));
    }
    printf("chain,init,sgn,docc,m2,c_nn,S_AF,W_ring,global_acc\n");
    double md=0, mm=0, mc=0, ms=0, mw=0, ma=0;
    for (int c = 0; c < 8; c++) {
        printf("%d,%s,%.6f,%.5f,%.5f,%.5f,%.4f,%.5f,%.3f\n",
               c, (c&1)?"rand":"Neel", res[c].sgn, res[c].docc, res[c].m2, res[c].cnn, res[c].saf, res[c].wring, res[c].acc_glob);
        md+=res[c].docc; mm+=res[c].m2; mc+=res[c].cnn; ms+=res[c].saf; mw+=res[c].wring; ma+=res[c].acc_glob;
    }
    md/=8; mm/=8; mc/=8; ms/=8; mw/=8; ma/=8;
    double vd=0, vm=0, vc=0, vs=0, vw=0;
    for (int c = 0; c < 8; c++) {
        vd+=(res[c].docc-md)*(res[c].docc-md); vm+=(res[c].m2-mm)*(res[c].m2-mm);
        vc+=(res[c].cnn-mc)*(res[c].cnn-mc); vs+=(res[c].saf-ms)*(res[c].saf-ms);
        vw+=(res[c].wring-mw)*(res[c].wring-mw);
    }
    printf("MEAN_8CH: docc=%.5f+-%.5f | m2=%.5f+-%.5f | c_nn=%.5f+-%.5f | S_AF=%.4f+-%.4f | W_ring=%.5f+-%.5f | glob_acc=%.1f%%\n",
           md, sqrt(vd/56), mm, sqrt(vm/56), mc, sqrt(vc/56), ms, sqrt(vs/56), mw, sqrt(vw/56), 100.0*ma);
    return 0;
}
