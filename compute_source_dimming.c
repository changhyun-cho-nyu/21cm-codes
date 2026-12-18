/*
 * compute_source_dimming.c
 * ========================
 * How much of the light of each voxel gets out through the gas around it, for the He II Lyman band (40.8-54.4 eV),
 * following Lumina's radiative transfer (Zier+26 Secs. 3.2-3.3; MRT_TRANSPARENT_EOS in RT_gpu_thermochemistry.cu):
 *   - the escape fractions are applied to the source (f_esc = 0.18 for stars, L_obs/L_bol for AGN): NOT here;
 *   - star-forming gas cells do not absorb; all other gas does, through H I and He I, from the source outwards.
 *     That is the B1280 field of opacity_cells.py (star-forming cells zero, every other cell kept);
 *   - photons are injected without a preferred direction: the mean over the directions is taken.
 *
 * The J codes multiply the shell-averaged emissivity by the direction-averaged transmission, which misses that the
 * absorbing gas sits around the sources (check_angular_covariance.py, job 33474872: J_dir/J_avg = 0.66 for stars and
 * 0.59 for AGN at render 501). The emissivity of voxel x is therefore to be multiplied by
 *     D(x) = T(x; r0) / <T(r0)>_box ,
 *     T(x; r0) = < exp(-sum_{r < r0} (n_HI s_HI + n_HeI s_HeI) (1+z)^2 ds) >_directions   from x outwards.
 * The box mean in the denominator is what the J codes already apply, so the average absorption is not counted twice.
 *
 * Whole box, every voxel (no sampling): along one direction the rays of all voxels cross the same relative voxels.
 * N_DIR Fibonacci directions, as compute_transmission_He.c, with the exact path length in every voxel crossed (steps of
 * half a voxel miss short crossings, which matters in the opaque voxels around the sources). The light of a voxel
 * starts uniformly inside it: direction d passes through the d-th point of a low-discrepancy sequence in the voxel,
 * and the emission is spread evenly over its chord there, of optical depth t: a factor (1 - exp(-t)) / t.
 * LIMIT: gas and sources are resolved to one voxel (0.39 cMpc at 1280^3); Lumina's RT absorbs cell by cell.
 *
 * Photon energy: n2 = the energy that arrives as He II Ly-alpha emitted at the field's own z (40.8 eV);
 *                n4 = the n >= 4 group of compute_transmission_He.c.
 *
 * Usage:   compute_source_dimming <opacity_NNN.hdf5> <n2|n4> <output.hdf5> <r0 [cMpc]> [r0 ...]      (r0 increasing)
 * Output:  T [n_r, N, N, N] float32, r_cMpc [n_r], mean_T [n_r]; D = T / mean_T
 * Compile: gcc -O3 -march=native -fopenmp compute_source_dimming.c -o compute_source_dimming -lhdf5 -lm
 */
#include <hdf5.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef N_DIR
#define N_DIR     192
#endif
#define MAX_R     16
#define CMPC_CGS  3.0857e24
#define E_LL_HE   54.418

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

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "Usage: %s <opacity_NNN.hdf5> <n2|n4> <output.hdf5> <r0 [cMpc]> [r0 ...]\n", argv[0]); return 1; }
    const char *fin = argv[1], *fout = argv[3];
    int nr = argc - 4;
    if (nr > MAX_R) die("too many radii", "");
    double E;
    if (!strcmp(argv[2], "n2")) E = 0.75 * E_LL_HE;
    else if (!strcmp(argv[2], "n4")) E = energy_n4();
    else { die("the line group must be n2 or n4, not", argv[2]); return 1; }
    H5Eset_auto(H5E_DEFAULT, NULL, NULL);
    FILE *t = fopen(fout, "r");
    if (t) { fclose(t); die("output exists:", fout); }

    hid_t f = H5Fopen(fin, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) die("cannot open", fin);
    double z = attr_d(f, "Redshift", fin), box = attr_d(f, "BoxSize_cMpc", fin);
    int N = 0;
    double cell, w;
    float *kap = read_field(f, "n_HI", &N);                    /* becomes the optical depth per voxel length */
    size_t N3 = (size_t)N * N * N;
    cell = box / N; w = (1 + z) * (1 + z) * cell * CMPC_CGS;
    float *he = read_field(f, "n_HeI", &N);
    H5Fclose(f);
    const double wH = sigma_HI(E) * w, wHe = sigma_HeI(E) * w;
    double sk = 0, kmax = 0; size_t bad = 0;
    #pragma omp parallel for reduction(+:sk,bad) reduction(max:kmax)
    for (size_t i = 0; i < N3; i++) {
        double a = kap[i], b = he[i];
        if (!(a >= 0 && a < 1e30 && b >= 0 && b < 1e30)) bad++;
        double k = a * wH + b * wHe;
        kap[i] = (float)k; sk += k; if (k > kmax) kmax = k;
    }
    free(he);
    if (bad) { fprintf(stderr, "ERROR: %zu voxels of %s are negative or not finite\n", bad, fin); return 1; }

    double rr[MAX_R];
    for (int q = 0; q < nr; q++) {
        char *e; rr[q] = strtod(argv[4 + q], &e);
        if (*e || !(rr[q] > 0) || (q && rr[q] <= rr[q - 1])) die("radii must be increasing positive numbers:", argv[4 + q]);
        if (rr[q] < 2 * cell) die("radius below two voxels:", argv[4 + q]);
        if (rr[q] > 0.5 * box) die("radius beyond half the box:", argv[4 + q]);
    }
    printf("%s: %d^3, z = %.5f, box %.3f cMpc; %s: E = %.3f eV, s_HI = %.4e, s_HeI = %.4e cm^2\n",
           fin, N, z, box, argv[2], E, sigma_HI(E), sigma_HeI(E));
    printf("mean optical depth per cMpc %.4e, largest of one voxel %.4g; %d directions, %d threads\n",
           sk / N3 / cell, kmax, N_DIR, omp_get_max_threads());
    fflush(stdout);

    /* the voxels crossed by each direction, relative to the starting voxel (0 <= off < N), and the length in each
     * [voxels], cut at every r0: seg_q = the r0 that ends with this piece (-1: none) */
    const double rmax = rr[nr - 1] / cell;
    const int mseg = (int)(3 * rmax) + 8 + nr;
    int *off = malloc((size_t)N_DIR * mseg * 3 * sizeof(int)), *seg_q = malloc((size_t)N_DIR * mseg * sizeof(int)), nseg[N_DIR];
    double chord[N_DIR];                                   /* length of the whole chord in the starting voxel */
    float *len = malloc((size_t)N_DIR * mseg * sizeof(float));
    float *T = calloc((size_t)nr * N3, sizeof(float));
    if (!off || !seg_q || !len || !T) die("malloc failed", "");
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
            len[h] = (float)(te - t); seg_q[h] = cut ? q++ : -1;
            t = te;
            if (!cut) { v[c] += n[c] > 0 ? 1 : -1; next[c] += 1 / fabs(n[c]); }
        }
        nseg[d] = m;
    }

    double t0 = omp_get_wtime();
    long done = 0;
    #pragma omp parallel
    {
        float *tau = malloc(N * sizeof(float)), *w0 = malloc(N * sizeof(float));
        double *acc = malloc((size_t)nr * N * sizeof(double));
        if (!tau || !w0 || !acc) die("malloc failed", "");
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < N; i++) {
            for (int jj = 0; jj < N; jj++) {
                memset(acc, 0, (size_t)nr * N * sizeof(double));
                for (int d = 0; d < N_DIR; d++) {
                    const float *own = kap + ((size_t)i * N + jj) * N, ch = (float)chord[d];
                    for (int k = 0; k < N; k++) {
                        float x = ch * own[k];
                        w0[k] = x > 1e-4f ? -expm1f(-x) / x : 1.0f - 0.5f * x;
                        tau[k] = 0.0f;
                    }
                    for (int j = 1; j < nseg[d]; j++) {                    /* piece 0 is the starting voxel: w0 */
                        const size_t h = (size_t)d * mseg + j;
                        const int *o = off + h * 3;
                        const float l = len[h];
                        size_t a = (size_t)(i + o[0]) % N, b = (size_t)(jj + o[1]) % N;
                        const float *row = kap + (a * N + b) * N;
                        const int k0 = o[2], m = N - k0;
                        for (int k = 0; k < m; k++)  tau[k] += l * row[k + k0];
                        for (int k = m; k < N; k++)  tau[k] += l * row[k - m];
                        if (seg_q[h] >= 0) {
                            double *A = acc + (size_t)seg_q[h] * N;
                            for (int k = 0; k < N; k++) A[k] += w0[k] * expf(-tau[k]);
                        }
                    }
                }
                for (int q = 0; q < nr; q++) {
                    float *out = T + (size_t)q * N3 + ((size_t)i * N + jj) * N;
                    for (int k = 0; k < N; k++) out[k] = (float)(acc[(size_t)q * N + k] / N_DIR);
                }
            }
            long dn;
            #pragma omp atomic capture
            dn = ++done;
            if (dn % (N > 20 ? N / 20 : 1) == 0) {
                #pragma omp critical
                { printf("  %ld/%d planes, %.1f min\n", dn, N, (omp_get_wtime() - t0) / 60); fflush(stdout); }
            }
        }
        free(tau); free(w0); free(acc);
    }

    double mean[MAX_R];
    for (int q = 0; q < nr; q++) {
        const float *p = T + (size_t)q * N3;
        double s = 0, mn = 1e30, mx = 0;
        #pragma omp parallel for reduction(+:s) reduction(min:mn) reduction(max:mx)
        for (size_t i = 0; i < N3; i++) { s += p[i]; if (p[i] < mn) mn = p[i]; if (p[i] > mx) mx = p[i]; }
        mean[q] = s / N3;
        printf("r0 = %7.3f cMpc: box-mean T %.5f, range %.4g .. %.4g\n", rr[q], mean[q], mn, mx);
    }

    char part[4096];
    if (snprintf(part, sizeof part, "%s.part", fout) >= (int)sizeof part) die("path too long:", fout);
    hid_t fo = H5Fcreate(part, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (fo < 0) die("cannot create", part);
    hsize_t dim[4] = {nr, N, N, N}, cnt[4] = {1, N, N, N}, n1 = nr;
    hid_t sp = H5Screate_simple(4, dim, NULL), ms = H5Screate_simple(4, cnt, NULL);
    hid_t ds4 = H5Dcreate(fo, "T", H5T_NATIVE_FLOAT, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    for (int q = 0; q < nr; q++) {
        hsize_t st[4] = {q, 0, 0, 0};
        H5Sselect_hyperslab(sp, H5S_SELECT_SET, st, NULL, cnt, NULL);
        if (H5Dwrite(ds4, H5T_NATIVE_FLOAT, ms, sp, H5P_DEFAULT, T + (size_t)q * N3) < 0) die("write failed:", part);
    }
    H5Dclose(ds4); H5Sclose(sp); H5Sclose(ms);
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
