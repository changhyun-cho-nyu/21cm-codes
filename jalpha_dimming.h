/*
 * jalpha_dimming.h
 * ================
 * Optional source dimming of the He II Lyman band for compute_Jalpha_He.c and compute_Jalpha_AGN.c (species He), on
 * top of the transmission of jalpha_transmission.h (JALPHA_NOTES 4.5). The codes multiply the shell-averaged
 * emissivity by the direction-averaged transmission, which misses that the absorbing gas sits around the sources. The
 * emissivity of every voxel is therefore multiplied, before the shell average, by
 *     D(x) = T(x; r0) / <T(r0)>_box
 * from compute_source_dimming.c: line n = 2 uses dimming_n2_NNN.hdf5, lines n >= 4 use dimming_n4_NNN.hdf5, NNN = the
 * TARGET snapshot at every emission redshift (as the frozen transmission). The scalar check prints the mean dimming of
 * the sources at every source snapshot: how well the map of the target fits the sources at earlier times.
 * Switched on at run time by two environment variables, both or none (none: the code does what it did before):
 *     DIM_DIR = directory of the dimming files,  DIM_R0 = r0 in cMpc, one of the radii stored in them.
 * A map finer than the source boxes is averaged over the map voxels inside each source voxel (T averaged: emission
 * uniform in the source voxel). Needs jalpha_transmission.h before it and a build with -DTRANSMISSION_DIR.
 */
#ifndef JALPHA_DIMMING_H
#define JALPHA_DIMMING_H

static int    DIM_ON = 0, DIM_SNAP = -1;
static double DIM_R0 = 0.0, DIM_Z = 0.0, DIM_BOX = 0.0, DIM_MEAN[2];
static char   DIM_DIR[1600];
static float *DIM_D[2] = {NULL, NULL};                 /* D on the source grid; [0] n = 2, [1] n >= 4 */
static double dim_mean_val[2][N_SNAPS];
static int    dim_mean_ok[2][N_SNAPS];

static void dim_die(const char *what, const char *path) {
    fprintf(stderr, "ERROR: source dimming: %s %s\n", what, path);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

/* settings from the environment of rank 0, the same for every rank */
static void dim_init(int snap, double z_obs, double box_mpc, int rank) {
    char r0s[64] = "";
    if (rank == 0) {
        const char *d = getenv("DIM_DIR"), *r = getenv("DIM_R0");
        int hd = d && *d, hr = r && *r;
        if (hd != hr) dim_die("set both DIM_DIR and DIM_R0, or neither", "");
        if (hd) {
            if (strlen(d) >= sizeof DIM_DIR) dim_die("DIM_DIR is too long:", d);
            if (strlen(r) >= sizeof r0s) dim_die("bad DIM_R0", r);
            strcpy(DIM_DIR, d); strcpy(r0s, r);
            char *e; DIM_R0 = strtod(r0s, &e);
            if (*e || !(DIM_R0 > 0)) dim_die("DIM_R0 is not a positive number:", r0s);
            DIM_ON = 1;
        }
    }
    MPI_Bcast(&DIM_ON, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&DIM_R0, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(DIM_DIR, sizeof DIM_DIR, MPI_CHAR, 0, MPI_COMM_WORLD);
    DIM_SNAP = snap; DIM_Z = z_obs; DIM_BOX = box_mpc;
#ifndef TRANSMISSION_DIR
    if (DIM_ON) dim_die("the code was built without -DTRANSMISSION_DIR", "");
#endif
    if (rank == 0) {
        if (DIM_ON) printf("  source dimming: %s/dimming_n{2,4}_%03d.hdf5, r0 = %g cMpc\n", DIM_DIR, snap, DIM_R0);
        else        printf("  source dimming: none (DIM_DIR and DIM_R0 not set)\n");
    }
}

/* load D of line group g on the N^3 source grid, once per rank */
static void dim_need(int g, int N) {
    if (!DIM_ON || DIM_D[g]) return;
    char path[1700];
    snprintf(path, sizeof path, "%s/dimming_n%d_%03d.hdf5", DIM_DIR, g == 0 ? 2 : 4, DIM_SNAP);
    hid_t f = H5Fopen(path, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) dim_die("cannot open", path);
    double z, box, E;
    const char *an[3] = {"Redshift", "BoxSize_cMpc", "E_eV"}; double *av[3] = {&z, &box, &E};
    for (int i = 0; i < 3; i++) {
        if (H5Aexists(f, an[i]) <= 0) dim_die("no attribute Redshift, BoxSize_cMpc or E_eV in", path);
        hid_t a = H5Aopen(f, an[i], H5P_DEFAULT);
        if (H5Aread(a, H5T_NATIVE_DOUBLE, av[i]) < 0) dim_die("cannot read the attributes of", path);
        H5Aclose(a);
    }
    if (fabs(z - DIM_Z) > 1e-4 || fabs(box - DIM_BOX) > 1e-3 * DIM_BOX) dim_die("other redshift or box:", path);
    if ((g == 0) != (E < 45.0)) dim_die("photon energy of the other line group:", path);     /* 40.8 and ~52.5 eV */

    hid_t d = H5Dopen(f, "T", H5P_DEFAULT);
    if (d < 0) dim_die("no dataset T in", path);
    hid_t s = H5Dget_space(d); hsize_t dm[4] = {0, 0, 0, 0};
    if (H5Sget_simple_extent_ndims(s) != 4) dim_die("T is not [n_r, N, N, N] in", path);
    H5Sget_simple_extent_dims(s, dm, NULL);
    int nr = (int)dm[0], M = (int)dm[1], fac = M / N, q = -1;
    if (dm[2] != dm[1] || dm[3] != dm[1] || fac < 1 || fac * N != M)
        dim_die("the map grid is not a whole multiple of the source grid:", path);
    double *rr = malloc(nr * sizeof(double)), *mm = malloc(nr * sizeof(double));
    hid_t d1 = H5Dopen(f, "r_cMpc", H5P_DEFAULT), d2 = H5Dopen(f, "mean_T", H5P_DEFAULT);
    if (!rr || !mm || d1 < 0 || d2 < 0 || H5Dread(d1, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, rr) < 0 ||
        H5Dread(d2, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, mm) < 0) dim_die("cannot read r_cMpc, mean_T of", path);
    for (int i = 0; i < nr; i++) if (fabs(rr[i] - DIM_R0) < 1e-6 * DIM_R0) q = i;
    if (q < 0) dim_die("DIM_R0 is not one of the radii stored in", path);
    const double mT = DIM_MEAN[g] = mm[q];
    H5Dclose(d1); H5Dclose(d2); free(rr); free(mm);
    if (!(mT > 0 && mT < 1)) dim_die("bad mean_T in", path);
#ifdef TRANSMISSION_DIR
    /* D = T/<T(r0)> takes out the mean absorption that the transmission applies: both must come from the same absorbers.
     * Small differences are normal (origin grid, emission inside the voxel); another absorber field differs by factors */
    double tauD = -log(mT), tauT = -log(trans_mean(g, DIM_R0));
    printf("  source dimming: mean optical depth to r0 = %g cMpc: %.5f (dimming map), %.5f (transmission)\n", DIM_R0, tauD, tauT);
    if (!(tauT > 0 && tauD / tauT < 1.5 && tauD / tauT > 1.0 / 1.5)) {
        fprintf(stderr, "ERROR: source dimming: %s and %s come from different absorbers (mean optical depth to r0: %.5f and %.5f)\n",
                path, TR_FILE, tauD, tauT);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#endif

    float *D = DIM_D[g] = malloc((size_t)N * N * N * sizeof(float));
    float *sl = malloc((size_t)fac * M * M * sizeof(float));       /* the map planes of one source plane */
    if (!D || !sl) dim_die("malloc failed for", path);
    hsize_t off[4] = {q, 0, 0, 0}, cnt[4] = {1, fac, M, M};
    hid_t ms = H5Screate_simple(4, cnt, NULL);
    const double norm = 1.0 / (mT * fac * fac * fac);
    double sum = 0.0; long bad = 0;
    for (int ix = 0; ix < N; ix++) {
        off[1] = (hsize_t)ix * fac;
        if (H5Sselect_hyperslab(s, H5S_SELECT_SET, off, NULL, cnt, NULL) < 0 ||
            H5Dread(d, H5T_NATIVE_FLOAT, ms, s, H5P_DEFAULT, sl) < 0) dim_die("cannot read T of", path);
        #pragma omp parallel for num_threads(N_OMP) reduction(+:sum,bad)
        for (int iy = 0; iy < N; iy++)
            for (int iz = 0; iz < N; iz++) {
                double t = 0.0;
                for (int a = 0; a < fac; a++)
                    for (int b = 0; b < fac; b++) {
                        const float *p = sl + ((size_t)a * M + iy * fac + b) * M + (size_t)iz * fac;
                        for (int c = 0; c < fac; c++) t += p[c];
                    }
                if (!(t >= 0 && t <= 1.001 * fac * fac * fac)) bad++;
                D[((size_t)ix * N + iy) * N + iz] = (float)(t * norm);
                sum += t * norm;
            }
    }
    H5Sclose(ms); H5Sclose(s); H5Dclose(d); H5Fclose(f); free(sl);
    if (bad) dim_die("values outside 0 .. 1 in", path);
    double mD = sum / ((double)N * N * N);
    if (fabs(mD - 1.0) > 1e-3) dim_die("the box mean of D is not 1 (mean_T does not belong to T):", path);
    printf("  source dimming: read %s (E = %.2f eV, <T(r0)> = %.5f, map %d^3 -> sources %d^3, <D> = %.6f)\n",
           path, E, mT, M, N, mD);
    fflush(stdout);
}

/* box mean of source x D for snapshot s and line group g, cached (scalar check, rank 0) */
static double dim_mean_of(int g, int s, const float *box, long N3) {
    if (!dim_mean_ok[g][s]) {
        const float *D = DIM_D[g];
        double m = 0.0;
        #pragma omp parallel for num_threads(N_OMP) reduction(+:m)
        for (long k = 0; k < N3; k++) m += (double)box[k] * D[k];
        dim_mean_val[g][s] = m / N3; dim_mean_ok[g][s] = 1;
    }
    return dim_mean_val[g][s];
}

/* mean dimming of the sources by source snapshot: the target map against the sources at earlier times (rank 0) */
static void dim_report(const double *src_mean, const double *z) {
    if (!DIM_ON) return;
    for (int g = 0; g < 2; g++) {
        int last = -1, n = 0;
        for (int s = N_SNAPS - 1; s >= 0; s--) if (dim_mean_ok[g][s]) { last = s; n++; }
        if (!n) continue;
        int every = n > 25 ? n / 25 : 1, j = 0;
        printf("\n  mean dimming of the sources, <source x D>/<source>, map of snapshot %d, lines %s (%d source snapshots):\n",
               DIM_SNAP, g == 0 ? "n = 2" : "n >= 4", n);
        for (int s = N_SNAPS - 1; s >= 0; s--) {
            if (!dim_mean_ok[g][s]) continue;
            if (j++ % every == 0 || s == last)
                printf("    snapshot %3d  z = %7.4f  %.5f\n", s, z[s], src_mean[s] > 0 ? dim_mean_val[g][s] / src_mean[s] : 0.0);
        }
    }
}

/* attributes of the output map (only with dimming on: otherwise the file is as before) */
static void dim_write_attrs(hid_t did) {
    if (!DIM_ON) return;
    char v[2048];
    snprintf(v, sizeof v, "%s/dimming_n{2,4}_%03d.hdf5", DIM_DIR, DIM_SNAP);
    hid_t sc = H5Screate(H5S_SCALAR), t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, sizeof v);
    hid_t a = H5Acreate(did, "source_dimming", t, sc, H5P_DEFAULT, H5P_DEFAULT);
    if (a < 0 || H5Awrite(a, t, v) < 0) dim_die("cannot write the attribute source_dimming", "");
    H5Aclose(a); H5Tclose(t);
    a = H5Acreate(did, "source_dimming_r0_cMpc", H5T_NATIVE_DOUBLE, sc, H5P_DEFAULT, H5P_DEFAULT);
    if (a < 0 || H5Awrite(a, H5T_NATIVE_DOUBLE, &DIM_R0) < 0) dim_die("cannot write the attribute source_dimming_r0_cMpc", "");
    H5Aclose(a); H5Sclose(sc);
}
#endif
