/*
 * jalpha_source_transmission.h
 * ============================
 * IGM absorption of the He II Lyman band from the source to the receiver, for compute_Jalpha_He.c and compute_Jalpha_AGN.c
 * (species He), as in Lumina's radiative transfer (JALPHA_NOTES 4.5). Before the shell average at the distance R, the
 * emissivity of every voxel x is multiplied by T(x; R) of compute_source_transmission.c: what is left of the light of x
 * after it crossed the gas around it out to R, mean over the directions. It replaces the transmission of
 * jalpha_transmission.h, the same absorption seen from the receiver, which misses that the sources sit in dense gas.
 * Line n = 2 uses srctrans_n2_NNN.hdf5, lines n >= 4 srctrans_n4_NNN.hdf5 (NNN = the target snapshot).
 * Switched on at run time by SRC_TRANS_DIR = the directory of these files (not set: the code does what it did before).
 * T is interpolated in ln R between the stored radii (T = 1 at R = 0). A map finer than the sources is averaged over the map
 * voxels of each source voxel. Needs jalpha_transmission.h before it: the box means of both must agree (checked).
 */
#ifndef JALPHA_SOURCE_TRANSMISSION_H
#define JALPHA_SOURCE_TRANSMISSION_H
#include <stdint.h>

static int       ST_ON = 0, ST_SNAP = -1, ST_G = -1, ST_NR = 0, ST_M = 0, ST_K[2] = {-1, -1};
static double    ST_Z = 0.0, ST_BOX = 0.0, *ST_R = NULL, *ST_MEAN = NULL;
static char      ST_DIR[1600], ST_PATH[1700];
static uint16_t *ST_T[2] = {NULL, NULL};               /* T x 65535 on the source grid at the radii ST_K[0], ST_K[1] */
typedef struct { const uint16_t *a, *b; float wa, wb, w1; double mean; } SrcTrans;   /* T = w1 + wa a + wb b */

static void st_die(const char *what, const char *path) {
    fprintf(stderr, "ERROR: source transmission: %s %s\n", what, path);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

static void st_init(int snap, double z_obs, double box_mpc, int rank) {      /* the setting of rank 0 for every rank */
    if (rank == 0) {
        const char *d = getenv("SRC_TRANS_DIR");
        if (d && *d) {
            if (strlen(d) >= sizeof ST_DIR) st_die("SRC_TRANS_DIR is too long:", d);
            strcpy(ST_DIR, d); ST_ON = 1;
        }
    }
    MPI_Bcast(&ST_ON, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(ST_DIR, sizeof ST_DIR, MPI_CHAR, 0, MPI_COMM_WORLD);
    ST_SNAP = snap; ST_Z = z_obs; ST_BOX = box_mpc;
#ifndef TRANSMISSION_DIR
    if (ST_ON) st_die("the code was built without -DTRANSMISSION_DIR", "");
#endif
    if (rank == 0 && ST_ON) printf("  absorption from each source outwards: %s/srctrans_n{2,4}_%03d.hdf5\n", ST_DIR, snap);
}

/* open line group g and read its radii (once per group) */
static void st_need(int g, double R_need) {
    if (!ST_ON || ST_G == g) return;
    snprintf(ST_PATH, sizeof ST_PATH, "%s/srctrans_n%d_%03d.hdf5", ST_DIR, g == 0 ? 2 : 4, ST_SNAP);
    hid_t f = H5Fopen(ST_PATH, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) st_die("cannot open", ST_PATH);
    double v[3]; const char *an[3] = {"Redshift", "BoxSize_cMpc", "E_eV"};
    for (int i = 0; i < 3; i++) {
        hid_t a = H5Aopen(f, an[i], H5P_DEFAULT);
        if (a < 0 || H5Aread(a, H5T_NATIVE_DOUBLE, &v[i]) < 0) st_die("cannot read Redshift, BoxSize_cMpc or E_eV of", ST_PATH);
        H5Aclose(a);
    }
    if (fabs(v[0] - ST_Z) > 1e-4 || fabs(v[1] - ST_BOX) > 1e-3 * ST_BOX) st_die("other redshift or box:", ST_PATH);
    if ((g == 0) != (v[2] < 45.0)) st_die("photon energy of the other line group:", ST_PATH);      /* 40.8, ~52.5 eV */
    hid_t d = H5Dopen(f, "T", H5P_DEFAULT);
    if (d < 0) st_die("no dataset T in", ST_PATH);
    hid_t s = H5Dget_space(d); hsize_t dm[4] = {0, 0, 0, 0};
    if (H5Sget_simple_extent_ndims(s) != 4) st_die("T is not [n_r, N, N, N] in", ST_PATH);
    H5Sget_simple_extent_dims(s, dm, NULL); H5Sclose(s); H5Dclose(d);
    ST_NR = (int)dm[0]; ST_M = (int)dm[1];
    free(ST_R); free(ST_MEAN);
    ST_R = malloc(ST_NR * sizeof(double)); ST_MEAN = malloc(ST_NR * sizeof(double));
    hid_t d1 = H5Dopen(f, "r_cMpc", H5P_DEFAULT), d2 = H5Dopen(f, "mean_T", H5P_DEFAULT);
    if (ST_NR < 2 || !ST_R || !ST_MEAN || d1 < 0 || d2 < 0 ||
        H5Dread(d1, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, ST_R) < 0 ||
        H5Dread(d2, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, ST_MEAN) < 0) st_die("cannot read r_cMpc, mean_T of", ST_PATH);
    H5Dclose(d1); H5Dclose(d2); H5Fclose(f);
    if (R_need > 1.01 * ST_R[ST_NR - 1]) st_die("the radii stop too early in", ST_PATH);
#ifdef TRANSMISSION_DIR
    /* the same rays from both ends: the box-mean optical depths must agree, to 15%. Within 8 voxels to 25% only: the receiver
       side starts its rays on voxel corners and samples every half voxel, so it misses part of the absorption there (158 at
       1280^3: 13.7% at 2 voxels, 4% at 8, 2% from 35 on). It enters only this check, not J. */
    double worst[2] = {0, 0}, rw[2] = {0, 0}; const double lim[2] = {0.25, 0.15};              /* within 8 voxels, beyond */
    for (int q = 0; q < ST_NR; q++) {
        const double x = ST_R[q] * ST_M / ST_BOX;              /* radius in voxels */
        if (x < 1.99) continue;                                /* below two voxels the receiver side is only interpolated */
        double m = trans_mean(g, ST_R[q]);
        if (m < 1e-3 && ST_MEAN[q] < 1e-3) continue;           /* no light left: only ray noise */
        double e = log(ST_MEAN[q]) / log(m) - 1; const int far = x >= 8;
        if (!(fabs(e) <= fabs(worst[far]))) { worst[far] = e; rw[far] = ST_R[q]; }
        if (!(fabs(worst[far]) < lim[far])) {
            fprintf(stderr, "ERROR: source transmission: %s and %s do not have the same absorbers: the mean optical depths differ "
                    "by %.1f%% at %.2f cMpc (limit %.0f%%)\n", ST_PATH, TR_FILE, 100 * worst[far], rw[far], 100 * lim[far]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    printf("  source transmission: %s, %d radii to %.1f cMpc; mean optical depth within %.1f%% of the receiver side (at %.2f cMpc), "
           "beyond 8 voxels %.1f%% (at %.2f cMpc)\n",
           ST_PATH, ST_NR, ST_R[ST_NR - 1], 100 * fabs(worst[0]), rw[0], 100 * fabs(worst[1]), rw[1]);
    fflush(stdout);
#endif
    ST_G = g; ST_K[0] = ST_K[1] = -1;
}

/* radius k of the open group into slot j, on the N^3 source grid */
static void st_load(int j, int k, int N) {
    const int M = ST_M, fac = M / N;
    if (fac < 1 || fac * N != M) st_die("the map grid is not a whole multiple of the source grid:", ST_PATH);
    if (!ST_T[j]) ST_T[j] = malloc((size_t)N * N * N * sizeof(uint16_t));
    uint16_t *sl = malloc((size_t)fac * M * M * sizeof(uint16_t));              /* the map planes of one source plane */
    if (!ST_T[j] || !sl) st_die("malloc failed for", ST_PATH);
    hid_t f = H5Fopen(ST_PATH, H5F_ACC_RDONLY, H5P_DEFAULT), d = H5Dopen(f, "T", H5P_DEFAULT), s = H5Dget_space(d);
    hsize_t off[4] = {k, 0, 0, 0}, cnt[4] = {1, fac, M, M};
    hid_t ms = H5Screate_simple(4, cnt, NULL);
    const int f3 = fac * fac * fac;
    double sum = 0.0;
    for (int ix = 0; ix < N; ix++) {
        off[1] = (hsize_t)ix * fac;
        if (H5Sselect_hyperslab(s, H5S_SELECT_SET, off, NULL, cnt, NULL) < 0 ||
            H5Dread(d, H5T_NATIVE_UINT16, ms, s, H5P_DEFAULT, sl) < 0) st_die("cannot read T of", ST_PATH);
        #pragma omp parallel for num_threads(N_OMP) reduction(+:sum)
        for (int iy = 0; iy < N; iy++)
            for (int iz = 0; iz < N; iz++) {
                long t = 0;
                for (int a = 0; a < fac; a++)
                    for (int b = 0; b < fac; b++) {
                        const uint16_t *p = sl + ((size_t)a * M + iy * fac + b) * M + (size_t)iz * fac;
                        for (int c = 0; c < fac; c++) t += p[c];
                    }
                ST_T[j][((size_t)ix * N + iy) * N + iz] = (uint16_t)((t + f3 / 2) / f3);
                sum += (double)t / f3;
            }
    }
    H5Sclose(ms); H5Sclose(s); H5Dclose(d); H5Fclose(f); free(sl);
    if (fabs(sum / 65535.0 / ((double)N * N * N) - ST_MEAN[k]) > 1e-4) st_die("T does not have its stored box mean in", ST_PATH);
    ST_K[j] = k;
}

/* T(x; R) for the sources of the shell at R (NULL when off) */
static const SrcTrans *st_at(double R, int N) {
    static SrcTrans o;
    if (!ST_ON) return NULL;
    int k = 0; double q;
    if (R <= ST_R[0]) {                                          /* between T = 1 at R = 0 and the first radius */
        if (ST_K[0] != 0) { if (ST_K[1] == 0) ST_K[1] = -1; st_load(0, 0, N); }
        q = R / ST_R[0];
        o.a = o.b = ST_T[0]; o.wa = (float)(q / 65535.0); o.wb = 0; o.w1 = (float)(1.0 - q);
        o.mean = 1.0 + q * (ST_MEAN[0] - 1.0);
        return &o;
    }
    while (k < ST_NR - 2 && ST_R[k + 1] < R) k++;
    q = log(R / ST_R[k]) / log(ST_R[k + 1] / ST_R[k]);
    if (q > 1.0) q = 1.0;
    if (ST_K[1] == k) {                                          /* R grows along a line: the upper one becomes the lower */
        uint16_t *t = ST_T[0]; ST_T[0] = ST_T[1]; ST_T[1] = t;
        int i = ST_K[0]; ST_K[0] = ST_K[1]; ST_K[1] = i;
    }
    if (ST_K[0] != k) st_load(0, k, N);
    if (ST_K[1] != k + 1) st_load(1, k + 1, N);
    o.a = ST_T[0]; o.b = ST_T[1]; o.wa = (float)((1.0 - q) / 65535.0); o.wb = (float)(q / 65535.0); o.w1 = 0;
    o.mean = ST_MEAN[k] + q * (ST_MEAN[k + 1] - ST_MEAN[k]);
    return &o;
}

/* out = src x T; returns the box mean of out, and that of src in *m0 */
static double st_multiply(const float *src, const SrcTrans *t, float *out, long N3, double *m0) {
    double s = 0.0, s0 = 0.0;
    const uint16_t *a = t->a, *b = t->b; const float wa = t->wa, wb = t->wb, w1 = t->w1;
    #pragma omp parallel for num_threads(N_OMP) reduction(+:s,s0)
    for (long i = 0; i < N3; i++) {
        out[i] = src[i] * (w1 + wa * a[i] + wb * b[i]);
        s += out[i]; s0 += src[i];
    }
    *m0 = s0 / N3;
    return s / N3;
}

static void st_write_attr(hid_t did) {                           /* only when on: otherwise the file is as before */
    if (!ST_ON) return;
    char v[2048];
    snprintf(v, sizeof v, "%s/srctrans_n{2,4}_%03d.hdf5: T(source; R), light of each source through the gas to the receiver",
             ST_DIR, ST_SNAP);
    hid_t sc = H5Screate(H5S_SCALAR), t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, sizeof v);
    hid_t a = H5Acreate(did, "source_transmission", t, sc, H5P_DEFAULT, H5P_DEFAULT);
    if (a < 0 || H5Awrite(a, t, v) < 0) st_die("cannot write the attribute source_transmission", "");
    H5Aclose(a); H5Tclose(t); H5Sclose(sc);
}
#endif
