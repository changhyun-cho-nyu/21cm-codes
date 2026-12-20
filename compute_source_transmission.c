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
 * r = R - s. The gas is the one of this snapshot along the whole path (as -DFROZEN_FIELD there). So the box mean of T(x; R)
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
 * Usage:   compute_source_transmission <opacity_NNN.hdf5> <n2|n4> <output.hdf5>
 * Output:  T [n_r, N, N, N] uint16 (T = value / 65535), r_cMpc [n_r], mean_T [n_r] (double, before the rounding)
 * Compile: gcc -O3 -march=native -fopenmp compute_source_transmission.c -o compute_source_transmission -lhdf5 -lm
 */
#include <hdf5.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static float *read_field(hid_t f, const char *name, int *N) {
    hid_t d = H5Dopen(f, name, H5P_DEFAULT);
    if (d < 0) die("no dataset", name);
    hid_t s = H5Dget_space(d); hsize_t dim[3] = {0, 0, 0};
    if (H5Sget_simple_extent_ndims(s) != 3) die("not a 3-d dataset:", name);
    H5Sget_simple_extent_dims(s, dim, NULL); H5Sclose(s);
    if (*N == 0) *N = (int)dim[0];
    if ((int)dim[0] != *N || dim[1] != dim[0] || dim[2] != dim[0]) die("unexpected shape of", name);
    float *a = malloc((size_t)*N * *N * *N * sizeof(float));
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "Usage: %s <opacity_NNN.hdf5> <n2|n4> <output.hdf5>\n", argv[0]); return 1; }
    const char *fin = argv[1], *fout = argv[3];
    double E; int nl;                                          /* nl: the line of the group that reaches farthest */
    if (!strcmp(argv[2], "n2")) { E = 0.75 * E_LL_HE; nl = 2; }
    else if (!strcmp(argv[2], "n4")) { E = energy_n4(); nl = 4; }
    else { die("the line group must be n2 or n4, not", argv[2]); return 1; }
    H5Eset_auto(H5E_DEFAULT, NULL, NULL);
    FILE *t = fopen(fout, "r");
    if (t) { fclose(t); die("output exists:", fout); }

    hid_t f = H5Fopen(fin, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) die("cannot open", fin);
    double z = attr_d(f, "Redshift", fin), box = attr_d(f, "BoxSize_cMpc", fin);
    int N = 0;
    float *kap = read_field(f, "n_HI", &N);                    /* becomes the optical depth per voxel length at r = 0 */
    const size_t N3 = (size_t)N * N * N;
    const double cell = box / N, w = (1 + z) * (1 + z) * cell * CMPC_CGS;
    float *he = read_field(f, "n_HeI", &N);
    H5Fclose(f);
    const double wH = sigma_HI(E) * w, wHe = sigma_HeI(E) * w;
    double sH = 0, sHe = 0, kmax = 0; size_t bad = 0;
    #pragma omp parallel for reduction(+:sH,sHe,bad) reduction(max:kmax)
    for (size_t i = 0; i < N3; i++) {
        double a = kap[i], b = he[i];
        if (!(a >= 0 && a < 1e30 && b >= 0 && b < 1e30)) bad++;
        a *= wH; b *= wHe;
        kap[i] = (float)(a + b); sH += a; sHe += b; if (a + b > kmax) kmax = a + b;
    }
    free(he);
    if (bad) { fprintf(stderr, "ERROR: %zu voxels of %s are negative or not finite\n", bad, fin); return 1; }
    if (!(sH + sHe > 0)) die("no absorbers in", fin);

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

    /* the voxels crossed by each direction, relative to the starting voxel (0 <= off < N), and for each the path length
     * weighted with exp(+c s) [voxels], cut at every radius: seg_q = the radius that ends with this piece (-1: none) */
    const double rmax = rr[nr - 1] / cell;
    const int mseg = (int)(3 * rmax) + 8 + nr;
    int *off = malloc((size_t)N_DIR * mseg * 3 * sizeof(int)), *seg_q = malloc((size_t)N_DIR * mseg * sizeof(int)), nseg[N_DIR];
    double chord[N_DIR];                                   /* length of the whole chord in the starting voxel */
    float *len = malloc((size_t)N_DIR * mseg * sizeof(float));
    float fade[MAX_R];                                     /* exp(-c R): tau(R) = fade x sum(len x kappa) */
    if (!off || !seg_q || !len) die("malloc failed", "");
    for (int q = 0; q < nr; q++) fade[q] = (float)exp(-c_mpc * rr[q]);
    const double ga = M_PI * (3.0 - sqrt(5.0)), g3 = 1.2207440846057596;             /* g3: root of x^4 = x + 1 */
    for (int d = 0; d < N_DIR; d++) {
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
        while (q < nr) {
            int c = next[0] <= next[1] ? (next[0] <= next[2] ? 0 : 2) : (next[1] <= next[2] ? 1 : 2);
            double te = next[c], rq = rr[q] / cell;
            int cut = rq <= te;
            if (cut) te = rq;
            if (m >= mseg) die("too many voxel crossings", "");
            size_t h = (size_t)d * mseg + m++;
            for (int e = 0; e < 3; e++) off[h * 3 + e] = (int)(((v[e] % N) + N) % N);
            len[h] = (float)((te - t) * exp(cv * 0.5 * (te + t)));                    /* c x one voxel ~ 1e-4 */
            seg_q[h] = cut ? q++ : -1;
            t = te;
            if (!cut) { v[c] += n[c] > 0 ? 1 : -1; next[c] += 1 / fabs(n[c]); }
        }
        nseg[d] = m;
    }

    char part[4096];
    if (snprintf(part, sizeof part, "%s.part", fout) >= (int)sizeof part) die("path too long:", fout);
    hid_t fo = H5Fcreate(part, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (fo < 0) die("cannot create", part);
    hsize_t dim[4] = {nr, N, N, N}, cnt[4] = {nr, 1, N, N}, n1 = nr;
    hid_t sp = H5Screate_simple(4, dim, NULL), ms = H5Screate_simple(4, cnt, NULL);
    hid_t ds4 = H5Dcreate(fo, "T", H5T_NATIVE_UINT16, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (ds4 < 0) die("cannot create the dataset T in", part);

    const double t0 = omp_get_wtime();
    long done = 0;
    double mean[MAX_R] = {0};
    #pragma omp parallel
    {
        float *tau = malloc(N * sizeof(float));
        double *acc = malloc((size_t)nr * N * sizeof(double)), msum[MAX_R] = {0};
        uint16_t *pl = malloc((size_t)nr * N * N * sizeof(uint16_t));            /* one plane at every radius */
        if (!tau || !acc || !pl) die("malloc failed", "");
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < N; i++) {
            for (int jj = 0; jj < N; jj++) {
                const float *own = kap + ((size_t)i * N + jj) * N;
                memset(acc, 0, (size_t)nr * N * sizeof(double));
                for (int d = 0; d < N_DIR; d++) {
                    memset(tau, 0, N * sizeof(float));
                    float l0 = 0.0f;                                       /* path from the starting point in its own voxel */
                    int j = 0;
                    for (; ; j++) {
                        const size_t h = (size_t)d * mseg + j;
                        l0 += len[h];
                        if (seg_q[h] < 0) { j++; break; }                  /* left the starting voxel */
                        double *A = acc + (size_t)seg_q[h] * N;
                        for (int k = 0; k < N; k++) A[k] += expf(-fade[seg_q[h]] * l0 * own[k]);
                    }
                    for (; j < nseg[d]; j++) {
                        const size_t h = (size_t)d * mseg + j;
                        const int *o = off + h * 3;
                        const float l = len[h];
                        size_t a = (size_t)(i + o[0]) % N, b = (size_t)(jj + o[1]) % N;
                        const float *row = kap + (a * N + b) * N;
                        const int k0 = o[2], m = N - k0;
                        for (int k = 0; k < m; k++)  tau[k] += l * row[k + k0];
                        for (int k = m; k < N; k++)  tau[k] += l * row[k - m];
                        if (seg_q[h] >= 0) {
                            const int q = seg_q[h];
                            double *A = acc + (size_t)q * N;
                            const float fq = fade[q], ch = (float)chord[d] * fq;
                            if (q < n_in) for (int k = 0; k < N; k++) A[k] += expf(-fq * (l0 * own[k] + tau[k]));
                            else for (int k = 0; k < N; k++) {             /* own voxel: mean over its chord */
                                float x = ch * own[k], w0 = x > 1e-4f ? -expm1f(-x) / x : 1.0f - 0.5f * x;
                                A[k] += w0 * expf(-fq * tau[k]);
                            }
                        }
                    }
                }
                for (int q = 0; q < nr; q++) {
                    uint16_t *out = pl + ((size_t)q * N + jj) * N;
                    for (int k = 0; k < N; k++) {
                        double v = acc[(size_t)q * N + k] / N_DIR;
                        msum[q] += v;
                        out[k] = (uint16_t)(v * 65535.0 + 0.5);
                    }
                }
            }
            #pragma omp critical
            {
                hsize_t st[4] = {0, i, 0, 0};
                if (H5Sselect_hyperslab(sp, H5S_SELECT_SET, st, NULL, cnt, NULL) < 0 ||
                    H5Dwrite(ds4, H5T_NATIVE_UINT16, ms, sp, H5P_DEFAULT, pl) < 0) die("write failed:", part);
                if (++done % (N > 40 ? N / 40 : 1) == 0) {
                    printf("  %ld/%d planes, %.1f min\n", done, N, (omp_get_wtime() - t0) / 60); fflush(stdout);
                }
            }
        }
        #pragma omp critical
        for (int q = 0; q < nr; q++) mean[q] += msum[q] / N3;
        free(tau); free(acc); free(pl);
    }
    H5Dclose(ds4); H5Sclose(sp); H5Sclose(ms);
    for (int q = 0; q < nr; q++) printf("R = %8.3f cMpc: box-mean T %.5f\n", rr[q], mean[q]);

    hid_t s1 = H5Screate_simple(1, &n1, NULL);
    hid_t d1 = H5Dcreate(fo, "r_cMpc", H5T_NATIVE_DOUBLE, s1, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hid_t d2 = H5Dcreate(fo, "mean_T", H5T_NATIVE_DOUBLE, s1, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (H5Dwrite(d1, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, rr) < 0 ||
        H5Dwrite(d2, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, mean) < 0) die("write failed:", part);
    H5Dclose(d1); H5Dclose(d2); H5Sclose(s1);
    write_d(fo, "Redshift", z); write_d(fo, "BoxSize_cMpc", box); write_d(fo, "E_eV", E); write_d(fo, "N_DIR", N_DIR);
    if (H5Fclose(fo) < 0) die("close failed:", part);
    if (rename(part, fout)) die("cannot rename to", fout);
    printf("wrote %s (%.1f min for the rays)\n", fout, (omp_get_wtime() - t0) / 60);
    return 0;
}
