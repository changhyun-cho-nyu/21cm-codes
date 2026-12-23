/*
 * compute_source_transmission.c
 * =============================
 * How much of the light of each source voxel is left after the distance R, for the He II Lyman band (40.8-54.4 eV), for
 * every R the J codes need (JALPHA_NOTES 4.5):
 *     T(x; R) = < exp(-tau(x, n, R)) >_n ,
 *     tau = sum_{0 < s < R} [n_HI s_HI(E) + n_HeI s_HeI(E)] (1+z')^2 ds   along the direction n from x outwards,
 * absorbed as in Lumina's radiative transfer (Zier+26 Secs. 3.2-3.3): star-forming cells do not absorb, all other gas does,
 * through H I and He I (the B1280 field of opacity_cells.py). The escape fractions are applied to the sources, not here.
 * The J codes multiply the emissivity of x by T(x; R) before they average it over the shell at R: the light of every source
 * is absorbed by the gas it really crosses to the distance of the receiver. No radius is chosen.
 *
 * Photon energy and expansion as in compute_transmission_He.c: the light reaches the receiver as n = 2 (n2, 40.8 eV) or the
 * n >= 4 group (n4) at the z of the field; at the distance r from the receiver it has E (1+z')/(1+z) and z' = z'(r), here
 * r = R - s. The gas: with the target's opacity file only, that snapshot along the whole path (as -DFROZEN_FIELD there); with
 * the opacity files of the earlier snapshots too (user, 2026-12-22), the gas evolves: at the distance r from the receiver the
 * snapshot nearest to z'(r) absorbs, as in compute_transmission_He.c (the paper's rule). So the box mean of T(x; R)
 * equals mean_T of that code (the same rays, reversed). w(r) = sigma(E) (1+z')^2 is used as w(0) exp(-c r), c from the box-mean
 * mix of H I and He I: the log prints how well that holds.
 *
 * Whole box, every voxel: along one direction the rays of all voxels cross the same relative voxels. N_DIR Fibonacci directions,
 * the exact path length in every voxel crossed. The light of a voxel starts uniformly inside it: direction d passes through the
 * d-th point of a low-discrepancy sequence, and the emission is spread evenly over its chord there, of optical depth t: a factor
 * (1 - exp(-t)) / t (for R below two voxels: the path from that point itself). LIMIT: gas and sources are resolved to one voxel (0.39 cMpc at 1280^3).
 *
 * Radii: 1/4, 1/2, 1, 1.5 and 2 voxels, then steps of 25%, at most 25 cMpc, to the largest distance of the line group (n = 2: 576 cMpc at z = 4).
 *
 * Evolving gas: field m absorbs for b_m <= r < b_m+1 (b: the distance of the redshift halfway to the next snapshot), so
 *     tau(R) = exp(-c R) sum_m [C_m(R - b_m) - C_m(R - b_m+1)],   C_m(s) = the running sum of field m from the source to s:
 * one pass through every field gives all radii. The voxel of the source takes the gas of its own time, r = R.
 *
 * Speed (2026-12-22; the arithmetic and its order are those of the version before, the output is the same bit for bit): tiles of
 * NI x NJ neighbouring rows together (the next step mostly needs the same rows), four steps per pass, memory spread over both sockets.
 *
 * Usage:   compute_source_transmission <opacity_NNN.hdf5> <n2|n4> <output.hdf5> [opacity files of the earlier snapshots]
 *          the earlier ones: every snapshot up to the farthest redshift and the next one beyond it (checked), any order; "z=11.93"
 *          in place of a file: a snapshot of this redshift exists (an error if its gas is needed)
 *          H I and He I: the exact weight at the middle of the range of each snapshot, exp(-c r) within it
 *          CHECK=<n> in the environment: the output file exists already; n blocks of NS planes, spread over the box, are computed
 *          again and every value is compared; nothing is written; exit code 1 if one differs
 * Output:  T [n_r, N, N, N] uint16 (T = value / 65535), r_cMpc [n_r], mean_T [n_r] (double, before the rounding)
 * Compile: gcc -O3 -march=native -fopenmp compute_source_transmission.c -o compute_source_transmission -lhdf5 -lm
 */
#define _GNU_SOURCE
#include <hdf5.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#ifndef N_DIR
#define N_DIR     192
#endif
#define MAX_R     96
#define CMPC_CGS  3.0857e24
#define E_LL_HE   54.418
#define C_CGS     2.99792458e10
#define H_0_CGS   (0.6766 * 100.0 * 3.241e-20)
#define OMEGA_M   0.30964144
#define OMEGA_L   0.6902672

#ifndef NI
#define NI        8                                             /* rows followed together: NI planes x NJ rows of each */
#endif
#ifndef NJ
#define NJ        8
#endif
#define NB        (NI * NJ)
#ifndef NS
#define NS        (8 * NI)                                      /* planes computed and written together */
#endif
#define MAX_F     24                                            /* absorber snapshots along the path */

/* as compute_transmission_He.c */
static const double F_REC[31] = {0, 0, 1.0, 0.0, 0.2609, 0.3078, 0.3259, 0.3353, 0.3410, 0.3448, 0.3476,
    0.3496, 0.3512, 0.3524, 0.3535, 0.3543, 0.3550, 0.3556, 0.3561, 0.3565, 0.3569,
    0.3572, 0.3575, 0.3578, 0.3580, 0.3582, 0.3584, 0.3586, 0.3587, 0.3589, 0.3590};
static double verner(double E, double E0, double s0, double ya, double P, double yw, double y0, double y1) {
    double x = E / E0 - y0, y = sqrt(x * x + y1 * y1);
    return s0 * 1e-18 * ((x - 1) * (x - 1) + yw * yw) * pow(y, 0.5 * P - 5.5) * pow(1 + sqrt(y / ya), -P);
}
static double sigma_HI(double E)  { return verner(E, 0.4298, 5.475e4, 32.88, 2.963, 0.0, 0.0, 0.0); }
static double sigma_HeI(double E) { return verner(E, 13.61, 949.2, 1.469, 3.188, 2.039, 0.4434, 2.136); }
static double energy_n4(void) {
    double e4 = 0.0, wsum = 0.0;
    for (int n = 4; n <= 30; n++) {
        double win = (1.0 - 1.0 / ((n + 1.0) * (n + 1.0))) / (1.0 - 1.0 / ((double)n * n)) - 1.0;
        e4 += F_REC[n] * win * E_LL_HE * (1.0 - 1.0 / (n * n)); wsum += F_REC[n] * win;
    }
    return e4 / wsum;
}

static void die(const char *m, const char *s) { fprintf(stderr, "ERROR: %s %s\n", m, s); exit(1); }

static double attr_d(hid_t f, const char *n, const char *path) {
    double v;
    if (H5Aexists(f, n) <= 0) { fprintf(stderr, "ERROR: %s has no attribute %s\n", path, n); exit(1); }
    hid_t a = H5Aopen(f, n, H5P_DEFAULT);
    if (H5Aread(a, H5T_NATIVE_DOUBLE, &v) < 0) die("cannot read attribute", n);
    H5Aclose(a);
    return v;
}

/* memory for a field, its pages first touched by all threads in turn: spread over the memory of both sockets */
static float *field_alloc(size_t n) {
    const size_t step = (size_t)1 << 21;
    char *a = aligned_alloc(step, (n * sizeof(float) + step - 1) / step * step);
    if (!a) return NULL;
#ifdef MADV_HUGEPAGE
    madvise(a, (n * sizeof(float) + step - 1) / step * step, MADV_HUGEPAGE);
#endif
    #pragma omp parallel for schedule(static, 1)
    for (size_t p = 0; p < n * sizeof(float); p += step)
        for (size_t b = p; b < p + step && b < n * sizeof(float); b += 4096) a[b] = 0;
    return (float *)a;
}

static float *read_field(hid_t f, const char *name, int *N) {
    hid_t d = H5Dopen(f, name, H5P_DEFAULT);
    if (d < 0) die("no dataset", name);
    hid_t s = H5Dget_space(d); hsize_t dim[3] = {0, 0, 0};
    if (H5Sget_simple_extent_ndims(s) != 3) die("not a 3-d dataset:", name);
    H5Sget_simple_extent_dims(s, dim, NULL); H5Sclose(s);
    if (*N == 0) *N = (int)dim[0];
    if ((int)dim[0] != *N || dim[1] != dim[0] || dim[2] != dim[0]) die("unexpected shape of", name);
    float *a = field_alloc((size_t)*N * *N * *N);
    if (!a || H5Dread(d, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, a) < 0) die("cannot read", name);
    H5Dclose(d);
    return a;
}

static void write_d(hid_t f, const char *n, double v) {
    hid_t s = H5Screate(H5S_SCALAR), a = H5Acreate(f, n, H5T_NATIVE_DOUBLE, s, H5P_DEFAULT, H5P_DEFAULT);
    if (H5Awrite(a, H5T_NATIVE_DOUBLE, &v) < 0) die("cannot write attribute", n);
    H5Aclose(a); H5Sclose(s);
}

/* comoving distance [cMpc] from z to z1 */
static double comoving(double z, double z1) {
    const int n = 2000; double s = 0, h = (z1 - z) / n;
    for (int i = 0; i < n; i++) { double x = 1 + z + (i + 0.5) * h; s += h / sqrt(OMEGA_M * x * x * x + OMEGA_L); }
    return s * C_CGS / H_0_CGS / CMPC_CGS;
}

/* one absorber snapshot: optical depth per voxel length, at r = 0 */
typedef struct { const char *path; double z, b; float *kap; double sH, sHe, kmax; } Gas;
static int by_z(const void *a, const void *b) { double x = ((const Gas *)a)->z, y = ((const Gas *)b)->z; return (x > y) - (x < y); }

static void gas_open(Gas *g, double *box) {
    if (!strncmp(g->path, "z=", 2)) { g->z = atof(g->path + 2); return; }
    hid_t f = H5Fopen(g->path, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) die("cannot open", g->path);
    g->z = attr_d(f, "Redshift", g->path); *box = attr_d(f, "BoxSize_cMpc", g->path);
    H5Fclose(f);
}

static void gas_read(Gas *g, int *N, double wH, double wHe) {
    hid_t f = H5Fopen(g->path, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) die("cannot open", g->path);
    float *kap = read_field(f, "n_HI", N), *he = read_field(f, "n_HeI", N);
    H5Fclose(f);
    const size_t N3 = (size_t)*N * *N * *N;
    double sH = 0, sHe = 0, kmax = 0; size_t bad = 0;
    #pragma omp parallel for reduction(+:sH,sHe,bad) reduction(max:kmax)
    for (size_t i = 0; i < N3; i++) {
        double a = kap[i], b = he[i];
        if (!(a >= 0 && a < 1e30 && b >= 0 && b < 1e30)) bad++;
        a *= wH; b *= wHe;
        kap[i] = (float)(a + b); sH += a; sHe += b; if (a + b > kmax) kmax = a + b;
    }
    free(he);
    if (bad) { fprintf(stderr, "ERROR: %zu voxels of %s are negative or not finite\n", bad, g->path); exit(1); }
    if (!(sH + sHe > 0)) die("no absorbers in", g->path);
    g->kap = kap; g->sH = sH; g->sHe = sHe; g->kmax = kmax;
}

/* the voxels crossed by one direction in one field: position relative to the starting voxel, weighted path length, and the cut
 * that ends the piece (-1: none). A cut adds the running sum to (sign > 0) or takes it from the optical depth of radius q. */
typedef struct { int n, exit; int *off, *cut; float *len; } Path;
typedef struct { double s; int q, sign; } Cut;
static int by_s(const void *a, const void *b) {
    const Cut *x = a, *y = b;
    return x->s != y->s ? (x->s > y->s) - (x->s < y->s) : (x->q > y->q) - (x->q < y->q);
}

/* tau[k] += l0 r0[k] , then l1 r1[k], ... : n steps in one pass over a row of N, each row read from its own start o (periodic).
 * The same operations in the same order for every k as n passes of one step. */
__attribute__((always_inline)) static inline void add_steps(float *restrict tau, const float *const *row, const int *o, const float *l, int n, int N) {
    int e[6], ne = 0;                                          /* where one of the rows wraps around */
    e[ne++] = 0;
    for (int i = 0; i < n; i++) {
        int x = N - o[i], p = ne;
        if (x == N) continue;
        while (p > 0 && e[p - 1] > x) p--;
        if (p > 0 && e[p - 1] == x) continue;
        for (int t = ne; t > p; t--) e[t] = e[t - 1];
        e[p] = x; ne++;
    }
    e[ne] = N;
    for (int p = 0; p < ne; p++) {
        const float *r[4];
        for (int i = 0; i < n; i++) r[i] = row[i] + (e[p] < N - o[i] ? o[i] : o[i] - N);
        if (n == 4) {
            const float *restrict a = r[0], *restrict b = r[1], *restrict c = r[2], *restrict d = r[3];
            const float la = l[0], lb = l[1], lc = l[2], ld = l[3];
            for (int k = e[p]; k < e[p + 1]; k++) {
                float t = tau[k];
                t += la * a[k]; t += lb * b[k]; t += lc * c[k]; t += ld * d[k];
                tau[k] = t;
            }
        } else for (int i = 0; i < n; i++) {
            const float *restrict a = r[i]; const float la = l[i];
            for (int k = e[p]; k < e[p + 1]; k++) tau[k] += la * a[k];
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <opacity_NNN.hdf5> <n2|n4> <output.hdf5> [opacity files of the earlier snapshots]\n", argv[0]);
        return 1;
    }
    const char *fin = argv[1], *fout = argv[3];
    const int n_check = getenv("CHECK") ? atoi(getenv("CHECK")) : 0, evolving = argc > 4;
    double E; int nl;                                          /* nl: the line of the group that reaches farthest */
    if (!strcmp(argv[2], "n2")) { E = 0.75 * E_LL_HE; nl = 2; }
    else if (!strcmp(argv[2], "n4")) { E = energy_n4(); nl = 4; }
    else { die("the line group must be n2 or n4, not", argv[2]); return 1; }
    H5Eset_auto(H5E_DEFAULT, NULL, NULL);
    FILE *t = fopen(fout, "r");
    if (t) { fclose(t); if (!n_check) die("output exists:", fout); }
    else if (n_check) die("CHECK: no file", fout);

    static Gas G[MAX_F + 1]; int ng = 0;                       /* the target, then the earlier snapshots by redshift */
    if (argc - 3 > MAX_F) die("too many opacity files", "");
    double box = 0, bx = 0;
    G[ng].path = fin; gas_open(&G[ng++], &box);
    for (int i = 4; i < argc; i++) {
        G[ng].path = argv[i]; bx = box; gas_open(&G[ng++], &bx);
        if (fabs(bx - box) > 1e-6 * box) die("other box size:", argv[i]);
    }
    qsort(G, ng, sizeof(Gas), by_z);
    if (G[0].path != fin) die("this file is not earlier than the target:", G[0].path);
    for (int m = 1; m < ng; m++) if (!(G[m].z > G[m - 1].z + 1e-6)) die("two files at the same redshift:", G[m].path);
    const double z = G[0].z;
    int N = 0;
    {   /* the grid size is needed before the first field is read */
        hid_t f = H5Fopen(fin, H5F_ACC_RDONLY, H5P_DEFAULT), d = H5Dopen(f, "n_HI", H5P_DEFAULT);
        if (d < 0) die("no dataset n_HI in", fin);
        hid_t sd = H5Dget_space(d); hsize_t dm[3] = {0, 0, 0};
        if (H5Sget_simple_extent_ndims(sd) != 3) die("not a 3-d dataset: n_HI of", fin);
        H5Sget_simple_extent_dims(sd, dm, NULL); H5Sclose(sd); H5Dclose(d); H5Fclose(f);
        N = (int)dm[0];
    }
    const size_t N3 = (size_t)N * N * N;
    const double cell = box / N, w = (1 + z) * (1 + z) * cell * CMPC_CGS;
    const double wH = sigma_HI(E) * w, wHe = sigma_HeI(E) * w;
    gas_read(&G[0], &N, wH, wHe);
    const double sH = G[0].sH, sHe = G[0].sHe, kmax = G[0].kmax;

    /* radii, and the weight w(r)/w(0) = exp(-c r) of the mean mix */
    const double zmax = (1 + z) * (1 - 1.0 / ((nl + 1.0) * (nl + 1.0))) / (1 - 1.0 / ((double)nl * nl)) - 1;
    const double Rmax = 1.0005 * comoving(z, zmax), fH = sH / (sH + sHe);
    double rr[MAX_R]; int nr = 0;
    for (int i = 0; i < 4; i++) rr[nr++] = cell * (double[]){0.25, 0.5, 1.0, 1.5}[i];
    const int n_in = nr;                                       /* radii below two voxels */
    for (double r = 2 * cell; r < Rmax * 0.98; r = fmin(1.25 * r, r + 25.0)) {
        if (nr == MAX_R - 1) die("too many radii", "");
        rr[nr++] = r;
    }
    rr[nr++] = Rmax;
    double sxy = 0, sxx = 0, worst = 0, worstH = 0, worstHe = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int i = 1; i <= 100; i++) {
            double zs = z + (zmax - z) * i / 100, r = comoving(z, zs), q = (1 + zs) / (1 + z);
            double gH = q * q * sigma_HI(E * q) / sigma_HI(E), gHe = q * q * sigma_HeI(E * q) / sigma_HeI(E);
            double y = -log(fH * gH + (1 - fH) * gHe);
            if (pass == 0) { sxy += r * y; sxx += r * r; }
            else {
                double e = exp(-sxy / sxx * r);
                worst = fmax(worst, fabs(e / (fH * gH + (1 - fH) * gHe) - 1));
                worstH = fmax(worstH, fabs(e / gH - 1)); worstHe = fmax(worstHe, fabs(e / gHe - 1));
            }
        }
    const double c_mpc = sxy / sxx, cv = c_mpc * cell;         /* per cMpc, per voxel */
    printf("%s: %d^3, z = %.5f, box %.3f cMpc; %s: E = %.3f eV, s_HI = %.4e, s_HeI = %.4e cm^2\n",
           fin, N, z, box, argv[2], E, sigma_HI(E), sigma_HeI(E));
    printf("mean optical depth per cMpc %.4e (H I share %.3f), largest of one voxel %.4g; %d directions, %d threads\n",
           (sH + sHe) / N3 / cell, fH, kmax, N_DIR, omp_get_max_threads());
    printf("%d radii %.3f .. %.1f cMpc (z' = %.4f); sigma(E) (1+z')^2 as exp(-%.4e r): within %.2f%% for the mean mix, "
           "%.1f%% for pure H I, %.1f%% for pure He I\n", nr, rr[0], rr[nr - 1], zmax, c_mpc, 100 * worst, 100 * worstH, 100 * worstHe);
    fflush(stdout);

    /* which snapshot absorbs at the distance r from the receiver: the nearest in redshift to z'(r) */
    int nf = 1;
    if (evolving) {
        if (G[ng - 1].z < zmax) die("the gas of the farthest redshift is missing, the opacity files end with", G[ng - 1].path);
        for (int m = 1; m < ng; m++) {
            double zb = 0.5 * (G[m - 1].z + G[m].z);
            if (zb >= zmax) break;
            G[m].b = comoving(z, zb); nf = m + 1;
        }
        if (nf > 1 && G[1].b < 4 * cell) die("the next snapshot is closer than four voxels:", G[1].path);
        for (int m = 1; m < nf; m++) {                         /* H I and He I at the middle of the snapshot's own range */
            const double rm = 0.5 * (G[m].b + (m + 1 < nf ? G[m + 1].b : Rmax)), g = exp(c_mpc * rm);
            double lo = z, hi = zmax;
            for (int i = 0; i < 50; i++) { double x = 0.5 * (lo + hi); if (comoving(z, x) < rm) lo = x; else hi = x; }
            const double qm = (1 + lo) / (1 + z);
            gas_read(&G[m], &N, sigma_HI(E * qm) * qm * qm * g * w, sigma_HeI(E * qm) * qm * qm * g * w);
        }
        printf("evolving gas, %d snapshots:\n", nf);
        for (int m = 0; m < nf; m++)
            printf("  z = %.4f from %7.2f cMpc, mean optical depth per cMpc %.4e, largest of one voxel %.4g  %s\n",
                   G[m].z, G[m].b, (G[m].sH + G[m].sHe) / N3 / cell, G[m].kmax, G[m].path);
    } else printf("the gas of this snapshot along the whole path\n");
    fflush(stdout);
    int mq[MAX_R];                                             /* the snapshot at the source, r = R */
    for (int q = 0; q < nr; q++) { mq[q] = 0; while (mq[q] + 1 < nf && rr[q] > G[mq[q] + 1].b) mq[q]++; }

    float fade[MAX_R];                                     /* exp(-c R): tau(R) = fade x sum(len x kappa) */
    for (int q = 0; q < nr; q++) fade[q] = (float)exp(-c_mpc * rr[q]);
    double chord[N_DIR];                                   /* length of the whole chord in the starting voxel */
    static Cut cuts[MAX_F][2 * MAX_R]; int ncut[MAX_F];
    for (int m = 0; m < nf; m++) {
        ncut[m] = 0;
        for (int q = 0; q < nr; q++) {
            if (mq[q] >= m) cuts[m][ncut[m]++] = (Cut){(rr[q] - G[m].b) / cell, q, 1};
            if (mq[q] > m) cuts[m][ncut[m]++] = (Cut){(rr[q] - G[m + 1].b) / cell, q, -1};
        }
        qsort(cuts[m], ncut[m], sizeof(Cut), by_s);
    }
    Path *P = calloc((size_t)nf * N_DIR, sizeof(Path));
    if (!P) die("malloc failed", "");
    const double ga = M_PI * (3.0 - sqrt(5.0)), g3 = 1.2207440846057596;             /* g3: root of x^4 = x + 1 */
    for (int fm = 0; fm < nf; fm++)
    for (int d = 0; d < N_DIR; d++) {
        const Cut *cu = cuts[fm]; const int nc = ncut[fm];
        const int mseg = (int)(3 * cu[nc - 1].s) + 8 + nc;
        Path *p = P + (size_t)fm * N_DIR + d;
        p->off = malloc((size_t)mseg * 3 * sizeof(int)); p->cut = malloc(mseg * sizeof(int)); p->len = malloc(mseg * sizeof(float));
        if (!p->off || !p->cut || !p->len) die("malloc failed", "");
        double zc = 1.0 - 2.0 * (d + 0.5) / N_DIR, s = sqrt(1.0 - zc * zc), ph = ga * d;
        double n[3] = {s * cos(ph), s * sin(ph), zc}, next[3];
        long v[3] = {0, 0, 0};
        for (int c = 0; c < 3; c++) {
            double u = fmod(0.5 + (d + 1) * pow(g3, -(c + 1)), 1.0);                  /* start inside the voxel */
            next[c] = n[c] > 0 ? (1 - u) / n[c] : n[c] < 0 ? -u / n[c] : 1e30;       /* distance to the next face */
            double back = n[c] > 0 ? u / n[c] : n[c] < 0 ? (u - 1) / n[c] : 1e30;     /* and to the one behind */
            if (c == 0 || back < chord[d]) chord[d] = back;
        }
        chord[d] += fmin(next[0], fmin(next[1], next[2]));
        double t = 0; int m = 0, q = 0;
        p->exit = -1;                                          /* the first piece outside the starting voxel */
        while (q < nc) {
            int c = next[0] <= next[1] ? (next[0] <= next[2] ? 0 : 2) : (next[1] <= next[2] ? 1 : 2);
            double te = next[c], rq = cu[q].s;
            int cut = rq <= te;
            if (cut) te = rq;
            if (m >= mseg) die("too many voxel crossings", "");
            for (int e = 0; e < 3; e++) p->off[m * 3 + e] = (int)(((v[e] % N) + N) % N);
            p->len[m] = (float)((te - t) * exp(cv * 0.5 * (te + t)));                 /* c x one voxel ~ 1e-4 */
            p->cut[m] = cut ? q++ : -1;
            m++;
            t = te;
            if (!cut) { v[c] += n[c] > 0 ? 1 : -1; next[c] += 1 / fabs(n[c]); if (p->exit < 0) p->exit = m; }
        }
        if (p->exit < 0) p->exit = m;
        p->n = m;
    }

    char part[4096];
    if (snprintf(part, sizeof part, "%s.part", fout) >= (int)sizeof part) die("path too long:", fout);
    hsize_t dim[4] = {nr, N, N, N}, n1 = nr;
    hid_t sp = H5Screate_simple(4, dim, NULL), fo, ds4;
    if (n_check) {
        fo = H5Fopen(fout, H5F_ACC_RDONLY, H5P_DEFAULT);
        ds4 = fo < 0 ? -1 : H5Dopen(fo, "T", H5P_DEFAULT);
        if (ds4 < 0) die("no dataset T in", fout);
        hid_t so = H5Dget_space(ds4);
        if (H5Sextent_equal(so, sp) <= 0) die("other radii or grid:", fout);
        H5Sclose(so);
    } else {
        fo = H5Fcreate(part, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        if (fo < 0) die("cannot create", part);
        ds4 = H5Dcreate(fo, "T", H5T_NATIVE_UINT16, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (ds4 < 0) die("cannot create the dataset T in", part);
    }

    const double t0 = omp_get_wtime();
    const int n_slab = (N + NS - 1) / NS, todo = n_check && n_check < n_slab ? n_check : n_slab;    /* CHECK: spread over the box */
    int planes = 0; unsigned long long differ = 0; double t_io = 0;
    double mean[MAX_R] = {0};
    const size_t N2 = (size_t)N * N;
    uint16_t *pl = malloc((size_t)nr * NS * N2 * sizeof(uint16_t)), *old = n_check ? malloc((size_t)nr * NS * N2 * sizeof(uint16_t)) : NULL;
    if (!pl || (n_check && !old)) die("malloc failed", "");
    for (int is = 0; is < todo; is++) {
        const int i_lo = (int)((long)is * n_slab / todo) * NS, np = N - i_lo < NS ? N - i_lo : NS;
        #pragma omp parallel
        {
            const size_t BN = (size_t)NB * N;
            float *tau = aligned_alloc(64, (BN * sizeof(float) + 63) / 64 * 64), *tq = NULL;     /* tq: from the nearer snapshots */
            if (nf > 1) tq = malloc((size_t)nr * BN * sizeof(float));
            double *acc = malloc((size_t)nr * BN * sizeof(double)), msum[MAX_R] = {0};
            if (!tau || !acc || (nf > 1 && !tq)) die("malloc failed", "");
            #pragma omp for collapse(2) schedule(dynamic, 1)
            for (int i0 = i_lo; i0 < i_lo + np; i0 += NI)
            for (int j0 = 0; j0 < N; j0 += NJ) {
                int ri[NB], rj[NB], nb = 0;                                /* the rows of this tile */
                for (int i = i0; i < i_lo + np && i < i0 + NI; i++)
                    for (int j = j0; j < N && j < j0 + NJ; j++) { ri[nb] = i; rj[nb++] = j; }
                memset(acc, 0, (size_t)nr * BN * sizeof(double));
                for (int d = 0; d < N_DIR; d++) {
                    for (int q = 0; q < nr; q++) if (mq[q] > 0) memset(tq + (size_t)q * BN, 0, (size_t)nb * N * sizeof(float));
                    float l0 = 0.0f;                                       /* path from the starting point in its own voxel */
                    for (int fm = 0; fm < nf; fm++) {
                        const Path *p = P + (size_t)fm * N_DIR + d;
                        const Cut *cu = cuts[fm];
                        const float *kap = G[fm].kap;
                        memset(tau, 0, BN * sizeof(float));
                        if (fm == 0) for (int h = 0; h < p->exit; h++) {
                            l0 += p->len[h];
                            if (p->cut[h] < 0) continue;
                            const int q = cu[p->cut[h]].q;
                            if (q >= n_in) continue;                       /* (a snapshot boundary: nothing outside yet) */
                            for (int b = 0; b < nb; b++) {
                                const float *own = kap + ((size_t)ri[b] * N + rj[b]) * N;
                                double *A = acc + ((size_t)q * NB + b) * N;
                                for (int k = 0; k < N; k++) A[k] += expf(-fade[q] * l0 * own[k]);
                            }
                        }
                        for (int h = p->exit; h < p->n; ) {
                            int n = 1;                                     /* steps up to the next cut, at most four */
                            while (n < 4 && h + n < p->n && p->cut[h + n - 1] < 0) n++;
                            if (n < 4) n = 1;
                            for (int b = 0; b < nb; b++) {
                                const float *row[4]; int o[4];
                                for (int e = 0; e < n; e++) {
                                    const int *of = p->off + (size_t)(h + e) * 3;
                                    row[e] = kap + ((size_t)((ri[b] + of[0]) % N) * N + (size_t)(rj[b] + of[1]) % N) * N;
                                    o[e] = of[2];
                                }
                                add_steps(tau + (size_t)b * N, row, o, p->len + h, n, N);
                            }
                            h += n;
                            if (p->cut[h - 1] < 0) continue;
                            const int q = cu[p->cut[h - 1]].q, plus = cu[p->cut[h - 1]].sign > 0;
                            if (mq[q] != fm) {                             /* a nearer snapshot: its part of the path */
                                float *restrict Q = tq + (size_t)q * BN;
                                if (plus) for (size_t k = 0; k < (size_t)nb * N; k++) Q[k] += tau[k];
                                else      for (size_t k = 0; k < (size_t)nb * N; k++) Q[k] -= tau[k];
                                continue;
                            }
                            const float fq = fade[q], ch = (float)chord[d] * fq;
                            for (int b = 0; b < nb; b++) {
                                const float *own = kap + ((size_t)ri[b] * N + rj[b]) * N, *tb = tau + (size_t)b * N;
                                double *A = acc + ((size_t)q * NB + b) * N;
                                if (q < n_in) for (int k = 0; k < N; k++) A[k] += expf(-fq * (l0 * own[k] + tb[k]));
                                else if (fm == 0) for (int k = 0; k < N; k++) {   /* own voxel: mean over its chord */
                                    float x = ch * own[k], w0 = x > 1e-4f ? -expm1f(-x) / x : 1.0f - 0.5f * x;
                                    A[k] += w0 * expf(-fq * tb[k]);
                                } else {
                                    const float *Q = tq + (size_t)q * BN + (size_t)b * N;
                                    for (int k = 0; k < N; k++) {
                                        float x = ch * own[k], w0 = x > 1e-4f ? -expm1f(-x) / x : 1.0f - 0.5f * x;
                                        A[k] += w0 * expf(-fq * (fmaxf(Q[k], 0.0f) + tb[k]));       /* Q: rounding < 0 */
                                    }
                                }
                            }
                        }
                        /* a source next to a boundary: the path in its snapshot ended inside the starting voxel */
                        for (int h = 0; fm > 0 && h < p->exit; h++) {
                            if (p->cut[h] < 0 || cu[p->cut[h]].sign < 0 || mq[cu[p->cut[h]].q] != fm) continue;
                            const int q = cu[p->cut[h]].q;
                            const float fq = fade[q], ch = (float)chord[d] * fq;
                            for (int b = 0; b < nb; b++) {
                                const float *own = kap + ((size_t)ri[b] * N + rj[b]) * N, *Q = tq + (size_t)q * BN + (size_t)b * N;
                                double *A = acc + ((size_t)q * NB + b) * N;
                                for (int k = 0; k < N; k++) {
                                    float x = ch * own[k], w0 = x > 1e-4f ? -expm1f(-x) / x : 1.0f - 0.5f * x;
                                    A[k] += w0 * expf(-fq * fmaxf(Q[k], 0.0f));
                                }
                            }
                        }
                    }
                }
                for (int b = 0; b < nb; b++)
                    for (int q = 0; q < nr; q++) {
                        uint16_t *out = pl + (((size_t)q * np + ri[b] - i_lo) * N + rj[b]) * N;
                        const double *A = acc + ((size_t)q * NB + b) * N;
                        for (int k = 0; k < N; k++) {
                            double v = A[k] / N_DIR;
                            msum[q] += v;
                            out[k] = (uint16_t)(v * 65535.0 + 0.5);
                        }
                    }
            }
            #pragma omp critical
            for (int q = 0; q < nr; q++) mean[q] += msum[q];
            free(tau); free(tq); free(acc);
        }
        const double t1 = omp_get_wtime();
        hsize_t st[4] = {0, i_lo, 0, 0}, cnt[4] = {nr, np, N, N};
        hid_t ms = H5Screate_simple(4, cnt, NULL);
        if (H5Sselect_hyperslab(sp, H5S_SELECT_SET, st, NULL, cnt, NULL) < 0) die("cannot select planes of", fout);
        if (n_check) {
            if (H5Dread(ds4, H5T_NATIVE_UINT16, ms, sp, H5P_DEFAULT, old) < 0) die("cannot read T of", fout);
            #pragma omp parallel for reduction(+:differ)
            for (size_t k = 0; k < (size_t)nr * np * N2; k++) differ += old[k] != pl[k];
        } else if (H5Dwrite(ds4, H5T_NATIVE_UINT16, ms, sp, H5P_DEFAULT, pl) < 0) die("write failed:", part);
        H5Sclose(ms);
        planes += np; t_io += omp_get_wtime() - t1;
        printf("  %d planes (%d-%d), %.1f min, of these %.1f for the file\n", planes, i_lo, i_lo + np - 1,
               (omp_get_wtime() - t0) / 60, t_io / 60); fflush(stdout);
    }
    for (int q = 0; q < nr; q++) mean[q] /= (double)planes * N2;
    free(pl); free(old);
    if (n_check) {
        const double tm = (omp_get_wtime() - t0 - t_io) / 60;
        printf("CHECK: %d planes, %llu values of %s, different: %llu\n", planes, (unsigned long long)nr * planes * N2, fout, differ);
        printf("%.2f min for the rays of %d planes, about %.1f min for all %d\n", tm, planes, tm * N / planes, N);
        return differ ? 1 : 0;
    }
    H5Dclose(ds4); H5Sclose(sp);
    for (int q = 0; q < nr; q++) printf("R = %8.3f cMpc: box-mean T %.5f\n", rr[q], mean[q]);

    hid_t s1 = H5Screate_simple(1, &n1, NULL);
    hid_t d1 = H5Dcreate(fo, "r_cMpc", H5T_NATIVE_DOUBLE, s1, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hid_t d2 = H5Dcreate(fo, "mean_T", H5T_NATIVE_DOUBLE, s1, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (H5Dwrite(d1, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, rr) < 0 ||
        H5Dwrite(d2, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, mean) < 0) die("write failed:", part);
    H5Dclose(d1); H5Dclose(d2); H5Sclose(s1);
    write_d(fo, "Redshift", z); write_d(fo, "BoxSize_cMpc", box); write_d(fo, "E_eV", E); write_d(fo, "N_DIR", N_DIR);
    write_d(fo, "frozen_field", evolving ? 0.0 : 1.0);
    {   /* the snapshots that absorb: redshift, and the distance from the receiver at which each begins */
        double az[MAX_F], ab[MAX_F]; hsize_t na = nf;
        for (int m = 0; m < nf; m++) { az[m] = G[m].z; ab[m] = G[m].b; }
        hid_t sa = H5Screate_simple(1, &na, NULL), e1 = H5Dcreate(fo, "absorber_z", H5T_NATIVE_DOUBLE, sa, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
              e2 = H5Dcreate(fo, "absorber_from_cMpc", H5T_NATIVE_DOUBLE, sa, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (H5Dwrite(e1, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, az) < 0 ||
            H5Dwrite(e2, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, ab) < 0) die("write failed:", part);
        H5Dclose(e1); H5Dclose(e2); H5Sclose(sa);
    }
    if (H5Fclose(fo) < 0) die("close failed:", part);
    if (rename(part, fout)) die("cannot rename to", fout);
    printf("wrote %s (%.1f min for the rays)\n", fout, (omp_get_wtime() - t0) / 60);
    return 0;
}
