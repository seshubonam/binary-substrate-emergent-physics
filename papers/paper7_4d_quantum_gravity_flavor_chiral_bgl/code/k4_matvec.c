/*
 * Fast zero-copy multi-threaded C/pthreads block-tensor matvec for 3+1D K_4 magnetically gauged chiral SMG.
 * Layout: X[si * n_flux + fi], where fi = (e1 * M + e2) * M + e3, si in [0..nf-1].
 * Zero temporary copies; parallelizes across fermion rows si using NTHREADS pthreads!
 */
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int axis;        /* 0 (e1), 1 (e2), 2 (e3) */
    int d;           /* positive shift d > 0 */
    const int *F_indptr;
    const int *F_indices;
    const double *F_data;
    const int *FT_indptr;
    const int *FT_indices;
    const double *FT_data;
} ShiftOp;

typedef struct {
    int tid, nthreads;
    int nf, M, n_flux;
    double mag_amp;
    const double *diag;
    const int *tree_indptr;
    const int *tree_indices;
    const double *tree_data;
    int n_shifts;
    const ShiftOp *shifts;
    const double *x;
    double *y;
} WorkCtx;

static void *worker_fn(void *arg) {
    WorkCtx *w = (WorkCtx *)arg;
    int nf = w->nf, M = w->M, nf_flux = w->n_flux;
    int M2 = M * M;
    int s0 = (nf * w->tid) / w->nthreads;
    int s1 = (nf * (w->tid + 1)) / w->nthreads;
    const double *x = w->x;
    double *y = w->y;
    const double *diag = w->diag;
    double ma = w->mag_amp;

    for (int si = s0; si < s1; si++) {
        double *yi = y + (size_t)si * nf_flux;
        const double *xi = x + (size_t)si * nf_flux;
        const double *di = diag + (size_t)si * nf_flux;

        /* 1. Diagonal electric energy */
        for (int f = 0; f < nf_flux; f++) {
            yi[f] = di[f] * xi[f];
        }

        /* 2. Tree-link hopping + SMG (acts identically on all n_flux slices) */
        int p0 = w->tree_indptr[si], p1 = w->tree_indptr[si + 1];
        for (int p = p0; p < p1; p++) {
            int col = w->tree_indices[p];
            double val = w->tree_data[p];
            const double *xc = x + (size_t)col * nf_flux;
            for (int f = 0; f < nf_flux; f++) {
                yi[f] += val * xc[f];
            }
        }

        /* 3. Loop-link hopping + SMG (canonical d > 0 shifts along axis 0, 1, 2) */
        for (int k = 0; k < w->n_shifts; k++) {
            const ShiftOp *op = &w->shifts[k];
            int axis = op->axis, d = op->d;

            /* Forward: Y[si, dst] += F[si, col] * X[col, src] */
            int fp0 = op->F_indptr[si], fp1 = op->F_indptr[si + 1];
            for (int p = fp0; p < fp1; p++) {
                int col = op->F_indices[p];
                double val = op->F_data[p];
                const double *xc = x + (size_t)col * nf_flux;
                if (axis == 0) {
                    int cnt = (M - d) * M2;
                    int off = d * M2;
                    for (int f = 0; f < cnt; f++) yi[f + off] += val * xc[f];
                } else if (axis == 1) {
                    int off = d * M;
                    for (int i1 = 0; i1 < M; i1++) {
                        int base = i1 * M2;
                        for (int i2 = 0; i2 < M - d; i2++) {
                            int b = base + i2 * M;
                            for (int i3 = 0; i3 < M; i3++) yi[b + off + i3] += val * xc[b + i3];
                        }
                    }
                } else {
                    for (int i12 = 0; i12 < M2; i12++) {
                        int b = i12 * M;
                        for (int i3 = 0; i3 < M - d; i3++) yi[b + i3 + d] += val * xc[b + i3];
                    }
                }
            }

            /* Backward (Hermitian conjugate): Y[si, src] += FT[si, col] * X[col, dst] */
            int bp0 = op->FT_indptr[si], bp1 = op->FT_indptr[si + 1];
            for (int p = bp0; p < bp1; p++) {
                int col = op->FT_indices[p];
                double val = op->FT_data[p];
                const double *xc = x + (size_t)col * nf_flux;
                if (axis == 0) {
                    int cnt = (M - d) * M2;
                    int off = d * M2;
                    for (int f = 0; f < cnt; f++) yi[f] += val * xc[f + off];
                } else if (axis == 1) {
                    int off = d * M;
                    for (int i1 = 0; i1 < M; i1++) {
                        int base = i1 * M2;
                        for (int i2 = 0; i2 < M - d; i2++) {
                            int b = base + i2 * M;
                            for (int i3 = 0; i3 < M; i3++) yi[b + i3] += val * xc[b + off + i3];
                        }
                    }
                } else {
                    for (int i12 = 0; i12 < M2; i12++) {
                        int b = i12 * M;
                        for (int i3 = 0; i3 < M - d; i3++) yi[b + i3] += val * xc[b + i3 + d];
                    }
                }
            }
        }

        /* 4. Live 3D magnetic plaquettes (ALL 4 faces + exact 3D Bianchi closure!) */
        if (M > 1) {
            /* Face 1: (+1, 0, 0) */
            int cnt1 = (M - 1) * M2;
            for (int f = 0; f < cnt1; f++) {
                yi[f + M2] += ma * xi[f];
                yi[f]      += ma * xi[f + M2];
            }
            /* Face 2: (0, +1, 0) */
            for (int i1 = 0; i1 < M; i1++) {
                int base = i1 * M2;
                for (int i2 = 0; i2 < M - 1; i2++) {
                    int b = base + i2 * M;
                    for (int i3 = 0; i3 < M; i3++) {
                        yi[b + M + i3] += ma * xi[b + i3];
                        yi[b + i3]     += ma * xi[b + M + i3];
                    }
                }
            }
            /* Face 3: (0, 0, +1) */
            for (int i12 = 0; i12 < M2; i12++) {
                int b = i12 * M;
                for (int i3 = 0; i3 < M - 1; i3++) {
                    yi[b + i3 + 1] += ma * xi[b + i3];
                    yi[b + i3]     += ma * xi[b + i3 + 1];
                }
            }
            /* Face 4 (3D Bianchi closure): (+1, +1, +1) */
            int step4 = M2 + M + 1;
            for (int i1 = 0; i1 < M - 1; i1++) {
                for (int i2 = 0; i2 < M - 1; i2++) {
                    int b = (i1 * M + i2) * M;
                    for (int i3 = 0; i3 < M - 1; i3++) {
                        int f = b + i3;
                        yi[f + step4] += ma * xi[f];
                        yi[f]         += ma * xi[f + step4];
                    }
                }
            }
        }
    }
    return NULL;
}

void k4_matvec_mt(
    int nthreads, int nf, int M, double mag_amp,
    const double *diag,
    const int *tree_indptr, const int *tree_indices, const double *tree_data,
    int n_shifts,
    const int *sh_axis, const int *sh_d,
    const int **sh_F_indptr, const int **sh_F_indices, const double **sh_F_data,
    const int **sh_FT_indptr, const int **sh_FT_indices, const double **sh_FT_data,
    const double *x, double *y
) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 16) nthreads = 16;
    ShiftOp shifts[64];
    for (int k = 0; k < n_shifts; k++) {
        shifts[k].axis = sh_axis[k];
        shifts[k].d = sh_d[k];
        shifts[k].F_indptr = sh_F_indptr[k];
        shifts[k].F_indices = sh_F_indices[k];
        shifts[k].F_data = sh_F_data[k];
        shifts[k].FT_indptr = sh_FT_indptr[k];
        shifts[k].FT_indices = sh_FT_indices[k];
        shifts[k].FT_data = sh_FT_data[k];
    }
    pthread_t th[16];
    WorkCtx ctx[16];
    int n_flux = M * M * M;
    for (int t = 0; t < nthreads; t++) {
        ctx[t].tid = t; ctx[t].nthreads = nthreads;
        ctx[t].nf = nf; ctx[t].M = M; ctx[t].n_flux = n_flux;
        ctx[t].mag_amp = mag_amp;
        ctx[t].diag = diag;
        ctx[t].tree_indptr = tree_indptr; ctx[t].tree_indices = tree_indices; ctx[t].tree_data = tree_data;
        ctx[t].n_shifts = n_shifts; ctx[t].shifts = shifts;
        ctx[t].x = x; ctx[t].y = y;
        if (t > 0) pthread_create(&th[t], NULL, worker_fn, &ctx[t]);
    }
    worker_fn(&ctx[0]);
    for (int t = 1; t < nthreads; t++) pthread_join(th[t], NULL);
}
