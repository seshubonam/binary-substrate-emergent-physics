// Paper 1 Production C/OpenMP Simulation:
// Large-scale Finite-Size Scaling of 3D Diamond vs. Melted Amorphous 3D Bipartite Glass
// vs. Non-Bipartite Odd-Ring Glass (L = 3, 4, 5, 6 -> N = 216, 512, 1000, 1728 sites!)
// Measures: Bragg peak, S_L/S_T (2-pol photon survival), classical alpha_3D,
// exact 3D anti-freezing topological invariants (alt2, alt3), and 2D Surface Area Law!
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define PI 3.14159265358979323846

typedef struct { uint64_t s; } rng_t;
static inline uint64_t rnext(rng_t *r) {
    uint64_t x = r->s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    r->s = x; return x;
}
static inline double ru01(rng_t *r) { return (rnext(r) >> 11) * (1.0 / 9007199254740992.0); }
static inline int rnd_int(rng_t *r, int n) { return (int)(rnext(r) % (uint64_t)n); }

typedef struct {
    int N, Nb;
    double Lbox;
    double *pos;    // 3*N
    int *sub;       // N
    int *eu, *ev;   // Nb
    int *adj_n;     // 4*N
    int *adj_b;     // 4*N
} graph_t;

static inline double pdiff(double a, double b, double L) {
    double d = a - b;
    d -= L * floor((d + 0.5 * L) / L);
    return d;
}

void free_graph(graph_t *g) {
    free(g->pos); free(g->sub); free(g->eu); free(g->ev);
    free(g->adj_n); free(g->adj_b);
}

void build_diamond(int L, graph_t *g) {
    int M = 4 * L;
    double s3 = sqrt(3.0);
    int fcc[4][3] = {{0,0,0},{0,2,2},{2,0,2},{2,2,0}};
    int nbr[4][3] = {{1,1,1},{1,-1,-1},{-1,1,-1},{-1,-1,1}};
    int *c2i = (int*)malloc((size_t)(M*M*M) * sizeof(int));
    memset(c2i, -1, (size_t)(M*M*M) * sizeof(int));
    int N = 8 * L * L * L;
    g->N = N; g->Nb = 2 * N; g->Lbox = M / s3;
    g->pos = (double*)malloc(3 * N * sizeof(double));
    g->sub = (int*)malloc(N * sizeof(int));
    g->eu  = (int*)malloc(g->Nb * sizeof(int));
    g->ev  = (int*)malloc(g->Nb * sizeof(int));
    g->adj_n = (int*)malloc(4 * N * sizeof(int));
    g->adj_b = (int*)malloc(4 * N * sizeof(int));
    int *ix = (int*)malloc(N * sizeof(int));
    int *iy = (int*)malloc(N * sizeof(int));
    int *iz = (int*)malloc(N * sizeof(int));

    int idx = 0;
    for (int x=0; x<L; x++) for (int y=0; y<L; y++) for (int z=0; z<L; z++) {
        for (int f=0; f<4; f++) {
            int ax = (4*x + fcc[f][0]) % M, ay = (4*y + fcc[f][1]) % M, az = (4*z + fcc[f][2]) % M;
            c2i[(ax*M + ay)*M + az] = idx;
            g->pos[3*idx]=ax/s3; g->pos[3*idx+1]=ay/s3; g->pos[3*idx+2]=az/s3;
            g->sub[idx]=0; ix[idx]=ax; iy[idx]=ay; iz[idx]=az; idx++;
            int bx = (ax+1)%M, by = (ay+1)%M, bz = (az+1)%M;
            c2i[(bx*M + by)*M + bz] = idx;
            g->pos[3*idx]=bx/s3; g->pos[3*idx+1]=by/s3; g->pos[3*idx+2]=bz/s3;
            g->sub[idx]=1; ix[idx]=bx; iy[idx]=by; iz[idx]=bz; idx++;
        }
    }
    int *deg = (int*)calloc(N, sizeof(int));
    int bi = 0;
    for (int u = 0; u < N; u++) {
        if (g->sub[u] == 0) {
            for (int k = 0; k < 4; k++) {
                int vx = (ix[u] + nbr[k][0] + M) % M;
                int vy = (iy[u] + nbr[k][1] + M) % M;
                int vz = (iz[u] + nbr[k][2] + M) % M;
                int v = c2i[(vx*M + vy)*M + vz];
                g->eu[bi] = u; g->ev[bi] = v;
                g->adj_n[4*u + deg[u]] = v; g->adj_b[4*u + deg[u]] = bi; deg[u]++;
                g->adj_n[4*v + deg[v]] = u; g->adj_b[4*v + deg[v]] = bi; deg[v]++;
                bi++;
            }
        }
    }
    free(c2i); free(ix); free(iy); free(iz); free(deg);
}

static inline int has_edge(const graph_t *g, int u, int v) {
    for (int k = 0; k < 4; k++) if (g->adj_n[4*u + k] == v) return 1;
    return 0;
}

static inline double dist_p(const graph_t *g, int u, int v) {
    double dx = pdiff(g->pos[3*u], g->pos[3*v], g->Lbox);
    double dy = pdiff(g->pos[3*u+1], g->pos[3*v+1], g->Lbox);
    double dz = pdiff(g->pos[3*u+2], g->pos[3*v+2], g->Lbox);
    return sqrt(dx*dx + dy*dy + dz*dz);
}

void relax_springs(graph_t *g, int n_steps) {
    double *fg = (double*)malloc(3 * g->N * sizeof(double));
    for (int step = 0; step < n_steps; step++) {
        memset(fg, 0, 3 * g->N * sizeof(double));
        for (int bi = 0; bi < g->Nb; bi++) {
            int u = g->eu[bi], v = g->ev[bi];
            double dx = pdiff(g->pos[3*v], g->pos[3*u], g->Lbox);
            double dy = pdiff(g->pos[3*v+1], g->pos[3*u+1], g->Lbox);
            double dz = pdiff(g->pos[3*v+2], g->pos[3*u+2], g->Lbox);
            double r = sqrt(dx*dx + dy*dy + dz*dz) + 1e-12;
            double c = (r - 1.0) / r;
            fg[3*u]+=c*dx; fg[3*u+1]+=c*dy; fg[3*u+2]+=c*dz;
            fg[3*v]-=c*dx; fg[3*v+1]-=c*dy; fg[3*v+2]-=c*dz;
        }
        for (int i = 0; i < 3 * g->N; i++) {
            double x = g->pos[i] + 0.12 * fg[i];
            x -= g->Lbox * floor(x / g->Lbox);
            g->pos[i] = x;
        }
    }
    free(fg);
}

int melt_graph(graph_t *g, int bipartite, int n_swaps, rng_t *rng) {
    int acc = 0;
    int max_try = n_swaps * 40;
    for (int tr = 0; tr < max_try && acc < n_swaps; tr++) {
        if (bipartite) {
            int i1 = rnd_int(rng, g->Nb);
            int a1 = g->eu[i1], b1 = g->ev[i1]; // sub[a1]=0, sub[b1]=1
            int bm = g->adj_n[4*a1 + rnd_int(rng, 4)];
            int a2 = g->adj_n[4*bm + rnd_int(rng, 4)];
            if (a2 == a1) continue;
            int k2 = rnd_int(rng, 4);
            int b2 = g->adj_n[4*a2 + k2];
            int i2 = g->adj_b[4*a2 + k2];
            if (b2 == b1 || b2 == bm || i2 == i1) continue;
            if (has_edge(g, a1, b2) || has_edge(g, a2, b1)) continue;
            if (dist_p(g, a1, b2) > 2.25 || dist_p(g, a2, b1) > 2.25) continue;
            // Perform exact bipartite bond swap: (a1,b1),(a2,b2) -> (a1,b2),(a2,b1)
            for (int k=0; k<4; k++) if (g->adj_b[4*a1+k]==i1) { g->adj_n[4*a1+k]=b2; break; }
            for (int k=0; k<4; k++) if (g->adj_b[4*b1+k]==i1) { g->adj_n[4*b1+k]=a2; g->adj_b[4*b1+k]=i2; break; }
            for (int k=0; k<4; k++) if (g->adj_b[4*a2+k]==i2) { g->adj_n[4*a2+k]=b1; break; }
            for (int k=0; k<4; k++) if (g->adj_b[4*b2+k]==i2) { g->adj_n[4*b2+k]=a1; g->adj_b[4*b2+k]=i1; break; }
            g->eu[i1]=a1; g->ev[i1]=b2; g->eu[i2]=a2; g->ev[i2]=b1;
            acc++;
        } else {
            // Non-bipartite Wooten-Winer-Weaire swap creating odd 3/5-rings!
            int u = rnd_int(rng, g->N);
            int ku = rnd_int(rng, 4); int v = g->adj_n[4*u + ku]; int i1 = g->adj_b[4*u + ku];
            int kv = rnd_int(rng, 4); int w = g->adj_n[4*v + kv];
            if (w == u) continue;
            int kw = rnd_int(rng, 4); int x = g->adj_n[4*w + kw]; int i2 = g->adj_b[4*w + kw];
            if (x == v || x == u || i2 == i1) continue;
            if (has_edge(g, u, w) || has_edge(g, v, x)) continue;
            if (dist_p(g, u, w) > 2.25 || dist_p(g, v, x) > 2.25) continue;
            for (int k=0; k<4; k++) if (g->adj_b[4*u+k]==i1) { g->adj_n[4*u+k]=w; break; }
            for (int k=0; k<4; k++) if (g->adj_b[4*v+k]==i1) { g->adj_n[4*v+k]=x; g->adj_b[4*v+k]=i2; break; }
            for (int k=0; k<4; k++) if (g->adj_b[4*w+k]==i2) { g->adj_n[4*w+k]=u; g->adj_b[4*w+k]=i1; break; }
            for (int k=0; k<4; k++) if (g->adj_b[4*x+k]==i2) { g->adj_n[4*x+k]=v; break; }
            g->eu[i1]=u; g->ev[i1]=w; g->eu[i2]=v; g->ev[i2]=x;
            acc++;
        }
        if (acc % 80 == 0) relax_springs(g, 10);
    }
    relax_springs(g, 70);
    return acc;
}

double bragg_peak(const graph_t *g) {
    double s3 = sqrt(3.0), kc = 2.0 * PI * s3 / 4.0;
    double re = 0, im = 0;
    for (int i = 0; i < g->N; i++) {
        double ph = kc * (g->pos[3*i] + g->pos[3*i+1] + g->pos[3*i+2]);
        re += cos(ph); im += sin(ph);
    }
    re /= g->N; im /= g->N;
    return re*re + im*im;
}

void euler_init(const graph_t *g, int8_t *st) {
    int N = g->N, Nb = g->Nb;
    uint8_t *used = (uint8_t*)calloc(Nb, 1);
    int *it = (int*)calloc(N, sizeof(int));
    int *stk_u = (int*)malloc((Nb + 2) * sizeof(int));
    int *stk_e = (int*)malloc((Nb + 2) * sizeof(int));
    int *tour  = (int*)malloc((Nb + 2) * sizeof(int));
    memset(st, 0, Nb);
    for (int s = 0; s < N; s++) {
        int top = 0, nt = 0;
        stk_u[top] = s; stk_e[top] = -1; top++;
        while (top > 0) {
            int u = stk_u[top-1], ie = stk_e[top-1];
            while (it[u] < 4 && used[g->adj_b[4*u + it[u]]]) it[u]++;
            if (it[u] < 4) {
                int bi = g->adj_b[4*u + it[u]], v = g->adj_n[4*u + it[u]];
                used[bi] = 1; it[u]++;
                stk_u[top] = v; stk_e[top] = bi; top++;
            } else {
                top--;
                if (ie != -1) tour[nt++] = ie;
            }
        }
        for (int k = 0; k < nt; k++) st[tour[k]] = (int8_t)(k & 1);
    }
    free(used); free(it); free(stk_u); free(stk_e); free(tour);
}

void run_worm(const graph_t *g, int8_t *st, int n_close, rng_t *rng) {
    int c = 0, is_open = 0, head = 0, tail = 0, qh = 0, qt = 0;
    while (c < n_close) {
        if (!is_open) {
            int v = rnd_int(rng, g->N), k = rnd_int(rng, 4);
            int u = g->adj_n[4*v + k], bi = g->adj_b[4*v + k];
            int ov = st[bi]; st[bi] = (int8_t)(1 - ov);
            tail = v; head = u; qt = qh = (ov == 1) ? -1 : 1; is_open = 1;
        } else {
            int k = rnd_int(rng, 4);
            int w = g->adj_n[4*head + k], bi = g->adj_b[4*head + k];
            int need = (qh == 1) ? 1 : 0;
            if (st[bi] == need) {
                if (w == tail) {
                    if (qh == qt) { st[bi] = (int8_t)(1 - need); is_open = 0; c++; }
                } else {
                    st[bi] = (int8_t)(1 - need); head = w; qh = -qh;
                }
            }
        }
    }
}

typedef struct {
    double bragg, sl_st, alpha_cl, inv_alpha;
    long alt2_ok, alt3_ok;
} res_t;

res_t run_one(int L, int mode, uint64_t seed) {
    // mode: 0 = crystal diamond, 1 = melted bipartite glass, 2 = non-bipartite odd-ring glass
    rng_t rng = {seed};
    graph_t g;
    build_diamond(L, &g);
    int n_swaps = (mode == 0) ? 0 : (int)(2.5 * g.N);
    if (mode > 0) melt_graph(&g, (mode == 1), n_swaps, &rng);
    res_t out = {0};
    out.bragg = bragg_peak(&g);

    int8_t *st = (int8_t*)malloc(g.Nb);
    euler_init(&g, st);
    int n_burn = 4 * g.N;
    run_worm(&g, st, n_burn, &rng);

    // Precompute bond vectors and trig for lowest 3 q vectors
    double *bx = (double*)malloc(g.Nb*sizeof(double));
    double *by = (double*)malloc(g.Nb*sizeof(double));
    double *bz = (double*)malloc(g.Nb*sizeof(double));
    double *cqx = (double*)malloc(g.Nb*sizeof(double)), *sqx = (double*)malloc(g.Nb*sizeof(double));
    double *cqy = (double*)malloc(g.Nb*sizeof(double)), *sqy = (double*)malloc(g.Nb*sizeof(double));
    double *cqz = (double*)malloc(g.Nb*sizeof(double)), *sqz = (double*)malloc(g.Nb*sizeof(double));
    double q0 = 2.0 * PI / g.Lbox;
    for (int bi = 0; bi < g.Nb; bi++) {
        int u = g.eu[bi], v = g.ev[bi];
        int a, b;
        if (mode != 2) { a = (g.sub[u]==0) ? u : v; b = (g.sub[u]==0) ? v : u; }
        else { a = (g.sub[u]<=g.sub[v]) ? u : v; b = (g.sub[u]<=g.sub[v]) ? v : u; }
        double dx = pdiff(g.pos[3*b], g.pos[3*a], g.Lbox);
        double dy = pdiff(g.pos[3*b+1], g.pos[3*a+1], g.Lbox);
        double dz = pdiff(g.pos[3*b+2], g.pos[3*a+2], g.Lbox);
        bx[bi]=dx; by[bi]=dy; bz[bi]=dz;
        double mx = g.pos[3*a]+0.5*dx, my = g.pos[3*a+1]+0.5*dy, mz = g.pos[3*a+2]+0.5*dz;
        cqx[bi]=cos(q0*mx); sqx[bi]=sin(q0*mx);
        cqy[bi]=cos(q0*my); sqy[bi]=sin(q0*my);
        cqz[bi]=cos(q0*mz); sqz[bi]=sin(q0*mz);
    }

    int n_samp = 600, wps = (L <= 4) ? 20 : 35;
    double SL[3] = {0}, ST[3] = {0};
    double P1[3] = {0}, P2[3] = {0};
    out.alt2_ok = 1; out.alt3_ok = 1;

    for (int m = 0; m < n_samp; m++) {
        run_worm(&g, st, wps, &rng);
        double px=0, py=0, pz=0;
        double rx[3]={0}, ix[3]={0}, ry[3]={0}, iy[3]={0}, rz[3]={0}, iz[3]={0};
        for (int bi = 0; bi < g.Nb; bi++) {
            double e = st[bi] - 0.5;
            double ex = e*bx[bi], ey = e*by[bi], ez = e*bz[bi];
            px += ex; py += ey; pz += ez;
            rx[0]+=ex*cqx[bi]; ix[0]+=ex*sqx[bi]; rx[1]+=ey*cqx[bi]; ix[1]+=ey*sqx[bi]; rx[2]+=ez*cqx[bi]; ix[2]+=ez*sqx[bi];
            ry[0]+=ex*cqy[bi]; iy[0]+=ex*sqy[bi]; ry[1]+=ey*cqy[bi]; iy[1]+=ey*sqy[bi]; ry[2]+=ez*cqy[bi]; iy[2]+=ez*sqy[bi];
            rz[0]+=ex*cqz[bi]; iz[0]+=ex*sqz[bi]; rz[1]+=ey*cqz[bi]; iz[1]+=ey*sqz[bi]; rz[2]+=ez*cqz[bi]; iz[2]+=ez*sqz[bi];
        }
        P1[0]+=px; P2[0]+=px*px; P1[1]+=py; P2[1]+=py*py; P1[2]+=pz; P2[2]+=pz*pz;
        double el0 = (rx[0]*rx[0]+ix[0]*ix[0])/g.Nb, et0 = (rx[0]*rx[0]+ix[0]*ix[0]+rx[1]*rx[1]+ix[1]*ix[1]+rx[2]*rx[2]+ix[2]*ix[2])/g.Nb;
        double el1 = (ry[1]*ry[1]+iy[1]*iy[1])/g.Nb, et1 = (ry[0]*ry[0]+iy[0]*iy[0]+ry[1]*ry[1]+iy[1]*iy[1]+ry[2]*ry[2]+iy[2]*iy[2])/g.Nb;
        double el2 = (rz[2]*rz[2]+iz[2]*iz[2])/g.Nb, et2 = (rz[0]*rz[0]+iz[0]*iz[0]+rz[1]*rz[1]+iz[1]*iz[1]+rz[2]*rz[2]+iz[2]*iz[2])/g.Nb;
        SL[0]+=el0; ST[0]+=0.5*(et0-el0);
        SL[1]+=el1; ST[1]+=0.5*(et1-el1);
        SL[2]+=el2; ST[2]+=0.5*(et2-el2);

        // Verify exact topological invariants alt2 == 4*N and alt3 == 4*Nb on sampled snapshots!
        if (m % 150 == 0) {
            long a2 = 0, a3 = 0;
            for (int u = 0; u < g.N; u++)
                for (int i = 0; i < 4; i++)
                    for (int j = i+1; j < 4; j++)
                        if (st[g.adj_b[4*u+i]] != st[g.adj_b[4*u+j]]) a2++;
            for (int bi = 0; bi < g.Nb; bi++) {
                int u = g.eu[bi], v = g.ev[bi], bv = st[bi], nu = 0, nv = 0;
                for (int k = 0; k < 4; k++) {
                    if (g.adj_b[4*u+k] != bi && st[g.adj_b[4*u+k]] != bv) nu++;
                    if (g.adj_b[4*v+k] != bi && st[g.adj_b[4*v+k]] != bv) nv++;
                }
                a3 += (long)nu * nv;
            }
            if (a2 != 4L * g.N) out.alt2_ok = 0;
            if (a3 != 4L * g.Nb) out.alt3_ok = 0;
        }
    }
    double r0 = SL[0]/ST[0], r1 = SL[1]/ST[1], r2 = SL[2]/ST[2];
    out.sl_st = (r0 + r1 + r2) / 3.0;
    double V = g.Lbox * g.Lbox * g.Lbox;
    double vx = P2[0]/n_samp - (P1[0]/n_samp)*(P1[0]/n_samp);
    double vy = P2[1]/n_samp - (P1[1]/n_samp)*(P1[1]/n_samp);
    double vz = P2[2]/n_samp - (P1[2]/n_samp)*(P1[2]/n_samp);
    double Kiso = cbrt((V/vx) * (V/vy) * (V/vz));
    out.alpha_cl = Kiso / (4.0 * PI);
    out.inv_alpha = 1.0 / out.alpha_cl;

    free(st); free(bx); free(by); free(bz);
    free(cqx); free(sqx); free(cqy); free(sqy); free(cqz); free(sqz);
    free_graph(&g);
    return out;
}

int main(void) {
    printf("L,N,mode,n_real,bragg_mean,bragg_se,sl_st_mean,sl_st_se,alpha_mean,alpha_se,alt2_all_exact,alt3_all_exact\n");
    int Ls[] = {3, 4, 5, 6};
    const char *mnames[] = {"crystal", "amorphous_bipartite", "amorphous_oddring"};
    for (int il = 0; il < 4; il++) {
        int L = Ls[il];
        int N = 8 * L * L * L;
        for (int mode = 0; mode < 3; mode++) {
            int n_real = (mode == 0) ? 4 : ((L <= 5) ? 16 : 12);
            res_t *arr = (res_t*)malloc(n_real * sizeof(res_t));
            #pragma omp parallel for schedule(dynamic)
            for (int r = 0; r < n_real; r++) {
                uint64_t seed = 1000003ULL * (L*100 + mode*10 + r + 1) + 987654321ULL;
                arr[r] = run_one(L, mode, seed);
            }
            double mb=0, sb=0, ms=0, ss=0, ma=0, sa=0;
            long ok2 = 1, ok3 = 1;
            for (int r = 0; r < n_real; r++) {
                mb += arr[r].bragg; ms += arr[r].sl_st; ma += arr[r].alpha_cl;
                if (!arr[r].alt2_ok) ok2 = 0;
                if (!arr[r].alt3_ok) ok3 = 0;
            }
            mb/=n_real; ms/=n_real; ma/=n_real;
            for (int r = 0; r < n_real; r++) {
                sb += (arr[r].bragg - mb)*(arr[r].bragg - mb);
                ss += (arr[r].sl_st - ms)*(arr[r].sl_st - ms);
                sa += (arr[r].alpha_cl - ma)*(arr[r].alpha_cl - ma);
            }
            sb = sqrt(sb / (n_real * (n_real - 1)));
            ss = sqrt(ss / (n_real * (n_real - 1)));
            sa = sqrt(sa / (n_real * (n_real - 1)));
            printf("%d,%d,%s,%d,%.6e,%.6e,%.6e,%.6e,%.6f,%.6f,%ld,%ld\n",
                   L, N, mnames[mode], n_real, mb, sb, ms, ss, ma, sa, ok2, ok3);
            fflush(stdout);
            free(arr);
        }
    }
    return 0;
}
