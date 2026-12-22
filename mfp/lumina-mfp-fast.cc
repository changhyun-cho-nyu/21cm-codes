/*!
 * \file    lumina-mfp-fast.cc
 *
 * The slabs step of lumina-mfp-split.cc with a faster ray loop (user, 2026-12-22). Same command line, same slab files,
 * bit-for-bit the same numbers; the merge is still done by lumina-mfp-split.
 *
 *   <exe> slabs <ren_dir> <slab_dir> <snap> <first> <last>
 *   <exe> time  <ren_dir> <slab_dir> <snap> <slab> <every>
 *       one cell in <every> of one slab with the original loop and with the fast one: speeds, and every ray compared.
 *       Writes nothing.
 *
 * Why it is faster, and why nothing changes:
 *  - A ray stops only where the interpolated fraction falls to 0.5. In a cell whose fraction is above 0.5 at all corners
 *    ("safe", one bit per cell) it cannot stop, so the fraction (16 bytes per cell, far apart in memory) is not read
 *    there. The steps from cell face to cell face are the same operations in the same order.
 *  - The rays of one row of cells in one direction are followed together, LANES at a time (vector instructions, and
 *    neighbouring rays use the same memory). Each cell still adds its directions in the original order.
 *  - Each thread counts in its own histograms (integers), added at the end of the slab.
 * Build with -ffp-contract=off (mfp/build_mfp_fast.sh): fused multiply-adds would change the last digit.
 */

#define main lumina_mfp_single_node_main     // its main is not used here
#include "lumina-mfp-hist-grid.cc"
#undef main
#include <cstdint>

static string slab_dir;
static vector<uint64_t> safe_bits;           // 1 = the ray cannot stop in this cell

static string slab_file(const myint ix) {
  char buf[32];
  snprintf(buf, sizeof(buf), "_%04lld.hdf5", (long long)ix);
  return slab_dir + "/slab" + snap_str + buf;
}

// ---------------------------------------------------------------------- the same functions as in lumina-mfp-split.cc
static void setup_histograms(const myint n_avgs) {
  n_bins = int(Ngrid) * n_bins_per_cell * n_loops_per_box;
  mfp_hist = vector<long long>(n_bins);
  mfp_hist_xHII = vector<long long>(n_xHII_bins * n_logR_bins);
  mfp_hist_logT = vector<long long>(n_logT_bins * n_logR_bins);
  mfp_hist_logD = vector<long long>(n_logD_bins * n_logR_bins);
  mfp_avgs = vector<float>(n_avgs);

  logR_min = log10(PixSize_cMpc / double(n_bins_per_cell));
  logR_max = log10(BoxSize_cMpc * double(n_loops_per_box));
  xHII_min = 0.5, xHII_max = 1.;
  logT_min = 10., logT_max = -10.;
  logD_min = 10., logD_max = -10.;
  #pragma omp parallel for reduction(min:logT_min,logD_min) reduction(max:logT_max,logD_max)
  for (myint i = 0; i < Ngrid3; ++i) {
    if (logT[i] < logT_min) logT_min = logT[i];
    if (logT[i] > logT_max) logT_max = logT[i];
    if (logD[i] < logD_min) logD_min = logD[i];
    if (logD[i] > logD_max) logD_max = logD[i];
  }
  iw_logR = double(n_logR_bins) / (logR_max - logR_min);
  iw_xHII = double(n_xHII_bins) / (xHII_max - xHII_min);
  iw_logT = double(n_logT_bins) / (logT_max - logT_min);
  iw_logD = double(n_logD_bins) / (logD_max - logD_min);

  // serial sums: the same value in every job with the same data
  for (myint i = 0; i < Ngrid3; ++i) { fp_x += HII_Fraction[i]; fp_T += logT[i]; fp_D += logD[i]; }
}

static string read_sha(hid_t f) {
  string sha = "?";
  hid_t at = H5Aopen(f, "src_sha1", H5P_DEFAULT);
  if (at < 0) return sha;
  hid_t ft = H5Aget_type(at); const size_t n = H5Tget_size(ft);
  hid_t mt = H5Tcopy(H5T_C_S1); H5Tset_size(mt, n);
  vector<char> buf(n + 1, 0);
  if (H5Aread(at, mt, buf.data()) >= 0) sha = string(buf.data());
  H5Tclose(mt); H5Tclose(ft); H5Aclose(at);
  return sha;
}

static myint checkpointed_slabs() {
  if (ckpt_dir.empty() || access(ckpt_file().c_str(), F_OK) != 0) return 0;
  hid_t f = H5Fopen(ckpt_file().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (f < 0) error("could not open " + ckpt_file());
  const string sha = read_sha(f);
  if (sha != MFP_SRC_SHA) error(ckpt_file() + " was written by build " + sha + ", this program includes " + string(MFP_SRC_SHA));
  if (ck_get_ll(f, "Ngrid") != Ngrid || ck_get_ll(f, "snap") != snap || ck_get_ll(f, "line") != CKPT_LINE)
    error(ckpt_file() + " is for another render, grid or line");
  const myint n = ck_get_ll(f, "next_slab");
  H5Fclose(f);
  return n;
}

static void write_slab(const myint ix) {
  char host[256] = "node";
  gethostname(host, sizeof(host) - 1);
  const string fin = slab_file(ix), tmp = fin + "." + host + "." + to_string((long long)getpid()) + ".tmp";
  hid_t f = H5Fcreate(tmp.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  if (f < 0) error("could not create " + tmp);
  ck_attr_ll(f, "slab", ix);
  ck_attr_ll(f, "Ngrid", Ngrid);
  ck_attr_ll(f, "snap", snap);
  ck_attr_ll(f, "line", CKPT_LINE);
  ck_attr_ll(f, "n_bins", n_bins);
  ck_attr_ll(f, "n_LOS", n_LOS);
  ck_attr_ll(f, "n_bins_per_cell", n_bins_per_cell);
  ck_attr_ll(f, "n_loops_per_box", n_loops_per_box);
  ck_attr_d(f, "logR_min", logR_min); ck_attr_d(f, "logR_max", logR_max);
  ck_attr_d(f, "logT_min", logT_min); ck_attr_d(f, "logT_max", logT_max);
  ck_attr_d(f, "logD_min", logD_min); ck_attr_d(f, "logD_max", logD_max);
  ck_attr_d(f, "fp_x", fp_x); ck_attr_d(f, "fp_T", fp_T); ck_attr_d(f, "fp_D", fp_D);
  {
    const string sha = MFP_SRC_SHA;
    hid_t st = H5Tcopy(H5T_C_S1); H5Tset_size(st, sha.size() + 1);
    hid_t sp = H5Screate(H5S_SCALAR);
    hid_t at = H5Acreate(f, "src_sha1", st, sp, H5P_DEFAULT, H5P_DEFAULT);
    if (at < 0 || H5Awrite(at, st, sha.c_str()) < 0) error("could not write attribute src_sha1");
    H5Aclose(at); H5Sclose(sp); H5Tclose(st);
  }
  ck_ds(f, "mfp_avgs", H5T_NATIVE_FLOAT, mfp_avgs.data(), hsize_t(Ngrid2));
  ck_ds(f, "mfp_hist", H5T_NATIVE_LLONG, mfp_hist.data(), mfp_hist.size());
  ck_ds(f, "mfp_hist_xHII", H5T_NATIVE_LLONG, mfp_hist_xHII.data(), mfp_hist_xHII.size());
  ck_ds(f, "mfp_hist_logT", H5T_NATIVE_LLONG, mfp_hist_logT.data(), mfp_hist_logT.size());
  ck_ds(f, "mfp_hist_logD", H5T_NATIVE_LLONG, mfp_hist_logD.data(), mfp_hist_logD.size());
  if (H5Fclose(f) < 0) error("H5Fclose failed for " + tmp);
  const int fd = open(tmp.c_str(), O_RDONLY);
  if (fd < 0 || fsync(fd) != 0) error("fsync failed for " + tmp);
  close(fd);
  if (rename(tmp.c_str(), fin.c_str()) != 0) error("could not rename " + tmp + " to " + fin);
}

// ----------------------------------------------------------------------------------------------- the fast ray loop

//! \brief One bit per cell: is the interpolated fraction above 0.5 in the whole cell? The margin 1e-6 is far above the
//!        rounding of the interpolation and of the position on the cell face (~1e-12).
static void make_safe_bits() {
  safe_bits.assign((Ngrid3 + 63) / 64, 0);
  #pragma omp parallel for
  for (myint w = 0; w < (myint)safe_bits.size(); ++w) {
    uint64_t b = 0;
    for (int k = 0; k < 64 && w * 64 + k < Ngrid3; ++k) {
      const myint i = w * 64 + k;
      const Vec3& g = HII_Gradient[i];
      const double lowest = double(HII_Fraction[i])
                          - 0.5 * (fabs(double(g.x)) + fabs(double(g.y)) + fabs(double(g.z)));
      if (lowest > 0.5 + 1e-6) b |= uint64_t(1) << k;
    }
    safe_bits[w] = b;
  }
}

//! \brief The interpolated fraction, as written in calculate_mfp_LOS().
static inline double fraction_at(const myint cell, const double x, const double y, const double z,
                                 const myint ix, const myint iy, const myint iz) {
  return HII_Fraction[cell]
       + HII_Gradient[cell].x * (x - centers[ix])
       + HII_Gradient[cell].y * (y - centers[iy])
       + HII_Gradient[cell].z * (z - centers[iz]);
}

static const int LANES = 16;

//! \brief calculate_mfp_LOS() for the cells iz_list[0..n-1] of the row (ix0, iy0), all in the direction k.
//!        SX, SY, SZ = sign of the components of k (0 = the component is zero: no step in that direction).
template <int SX, int SY, int SZ>
static void trace_row(const myint ix0, const myint iy0, const int* iz_list, const int n,
                      const double kx, const double ky, const double kz, double* out) {
  const int64_t N = Ngrid;
  const double ND = Ngrid_double, lmax = l_max;
  const uint64_t* const bits = safe_bits.data();
  double x[LANES], y[LANES], z[LANES], l_tot[LANES], l[LANES], HII[LANES];
  int64_t ix[LANES], iy[LANES], iz[LANES], cell[LANES], safe[LANES], sx[LANES], sy[LANES], sz[LANES];
  int id[LANES];
  bool done[LANES];
  int next = 0, m = 0;                       // next ray to start, rays being followed

  auto start = [&](const int j) {            // start the next ray in lane j
    id[j] = next;
    ix[j] = ix0; iy[j] = iy0; iz[j] = iz_list[next++];
    x[j] = centers[ix[j]]; y[j] = centers[iy[j]]; z[j] = centers[iz[j]];
    l_tot[j] = 0.;
    cell[j] = (ix[j] * N + iy[j]) * N + iz[j];
    HII[j] = HII_Fraction[cell[j]];
    safe[j] = (bits[cell[j] >> 6] >> (cell[j] & 63)) & 1;
    done[j] = false;
  };
  // unused lanes keep a valid cell, so the loops over all lanes read inside the arrays
  for (int j = 0; j < LANES; ++j) {
    x[j] = y[j] = z[j] = 0.5; l_tot[j] = l[j] = HII[j] = 0.;
    ix[j] = iy[j] = iz[j] = cell[j] = 0; safe[j] = 1; sx[j] = sy[j] = sz[j] = 0; id[j] = -1; done[j] = false;
  }
  while (m < LANES && next < n) start(m++);

  while (m > 0) {
    // distance to the nearest face; for equal distances x before y before z, as in the original
    #pragma omp simd
    for (int j = 0; j < LANES; ++j) {
      const double lx = SX ? (double(SX > 0 ? ix[j] + 1 : ix[j]) - x[j]) / kx : lmax;
      const double ly = SY ? (double(SY > 0 ? iy[j] + 1 : iy[j]) - y[j]) / ky : lmax;
      const double lz = SZ ? (double(SZ > 0 ? iz[j] + 1 : iz[j]) - z[j]) / kz : lmax;
      double lj = lx;
      const bool by = ly < lj;
      lj = by ? ly : lj;
      const bool bz = lz < lj;
      lj = bz ? lz : lj;
      sz[j] = bz ? 1 : 0;
      sy[j] = (by && !bz) ? 1 : 0;
      sx[j] = (by || bz) ? 0 : 1;
      lj = lj < 0. ? 0. : lj;
      l[j] = lj;
      x[j] += lj * kx; y[j] += lj * ky; z[j] += lj * kz;
    }
    // cells where the ray may stop: the fraction at the exit face
    int64_t n_safe = 0;
    #pragma omp simd reduction(+:n_safe)
    for (int j = 0; j < LANES; ++j) n_safe += safe[j];
    if (n_safe != LANES)
      for (int j = 0; j < m; ++j)
        if (!safe[j]) {
          const double prev = HII[j];
          HII[j] = fraction_at(cell[j], x[j], y[j], z[j], ix[j], iy[j], iz[j]);
          if (HII[j] <= 0.5) {
            l[j] *= (0.5 - prev) / (HII[j] - prev);
            done[j] = true;
          }
        }
    // step into the next cell (periodic box)
    int64_t n_go = 0;
    #pragma omp simd reduction(+:n_go)
    for (int j = 0; j < LANES; ++j) {
      l_tot[j] += l[j];
      int64_t a = ix[j] + SX * sx[j], b = iy[j] + SY * sy[j], c = iz[j] + SZ * sz[j];
      if (SX > 0) { x[j] = a == N ? x[j] - ND : x[j]; a = a == N ? 0 : a; }
      if (SX < 0) { x[j] = a < 0 ? x[j] + ND : x[j]; a = a < 0 ? N - 1 : a; }
      if (SY > 0) { y[j] = b == N ? y[j] - ND : y[j]; b = b == N ? 0 : b; }
      if (SY < 0) { y[j] = b < 0 ? y[j] + ND : y[j]; b = b < 0 ? N - 1 : b; }
      if (SZ > 0) { z[j] = c == N ? z[j] - ND : z[j]; c = c == N ? 0 : c; }
      if (SZ < 0) { z[j] = c < 0 ? z[j] + ND : z[j]; c = c < 0 ? N - 1 : c; }
      ix[j] = a; iy[j] = b; iz[j] = c;
      const int64_t cj = (a * N + b) * N + c;
      cell[j] = cj;
      safe[j] = int64_t((bits[cj >> 6] >> (cj & 63)) & 1);
      n_go += (safe[j] != 0 && l_tot[j] < lmax) ? 1 : 0;
    }
    if (n_go == LANES && n_safe == LANES) continue;
    for (int j = 0; j < m; ++j) {
      if (!done[j]) {
        if (!safe[j]) {                      // the fraction at the entry face
          HII[j] = fraction_at(cell[j], x[j], y[j], z[j], ix[j], iy[j], iz[j]);
          done[j] = !(HII[j] > 0.5);
        }
        if (!(l_tot[j] < lmax)) done[j] = true;
      }
      if (!done[j]) continue;
      double r = l_tot[j];
      if (r > l_max) r = l_max;
      if (r < l_min) r = l_min;
      out[id[j]] = r;
      if (next < n) { start(j); continue; }
      --m;                                   // no ray left to start: the last lane moves here
      if (j != m) {
        x[j] = x[m]; y[j] = y[m]; z[j] = z[m]; l_tot[j] = l_tot[m]; HII[j] = HII[m];
        ix[j] = ix[m]; iy[j] = iy[m]; iz[j] = iz[m]; cell[j] = cell[m]; safe[j] = safe[m];
        id[j] = id[m]; done[j] = done[m];
        --j;                                 // it has not been looked at in this step
      }
      // a parked lane: walks around in the box and is not looked at
      l_tot[m] = 0.; safe[m] = 1; done[m] = false; id[m] = -1;
    }
  }
}

typedef void (*TraceRow)(const myint, const myint, const int*, const int, const double, const double, const double, double*);
template <int SX, int SY> static TraceRow pick_z(const double kz) {
  return kz > 0. ? trace_row<SX, SY, 1> : kz < 0. ? trace_row<SX, SY, -1> : trace_row<SX, SY, 0>;
}
template <int SX> static TraceRow pick_y(const double ky, const double kz) {
  return ky > 0. ? pick_z<SX, 1>(kz) : ky < 0. ? pick_z<SX, -1>(kz) : pick_z<SX, 0>(kz);
}
static TraceRow pick(const double kx, const double ky, const double kz) {
  return kx > 0. ? pick_y<1>(ky, kz) : kx < 0. ? pick_y<-1>(ky, kz) : pick_y<0>(ky, kz);
}

static int clip_bin(const double v, const int n) { const int i = floor(v); return i < 0 ? 0 : i >= n ? n - 1 : i; }

//! \brief calculate_mfp_avg() for all cells of the x-slab ix, with its histograms.
static void compute_slab_fast(const myint ix) {
  #pragma omp parallel
  {
    vector<long long> h(n_bins), hx(mfp_hist_xHII.size()), hT(mfp_hist_logT.size()), hD(mfp_hist_logD.size());
    vector<int> iz_list(Ngrid), bx(Ngrid), bT(Ngrid), bD(Ngrid);
    vector<double> mfp(Ngrid), sum(Ngrid);
    #pragma omp for schedule(dynamic, 1)
    for (myint iy = 0; iy < Ngrid; ++iy) {
      const myint row = (ix * Ngrid + iy) * Ngrid;
      int n = 0;
      for (myint iz = 0; iz < Ngrid; ++iz) {
        mfp_avgs[iy * Ngrid + iz] = 0.f;
        const myint c = row + iz;
        if (HII_Fraction[c] <= 0.5) continue;
        iz_list[n] = int(iz); sum[n] = 0.;
        bx[n] = clip_bin(iw_xHII * (HII_Fraction[c] - xHII_min), n_xHII_bins);
        bT[n] = clip_bin(iw_logT * (logT[c] - logT_min), n_logT_bins);
        bD[n] = clip_bin(iw_logD * (logD[c] - logD_min), n_logD_bins);
        ++n;
      }
      if (n == 0) continue;
      for (int i_LOS = 0; i_LOS < n_LOS; ++i_LOS) {
        const vector<double>& k = directions[i_LOS];
        pick(k[0], k[1], k[2])(ix, iy, iz_list.data(), n, k[0], k[1], k[2], mfp.data());
        for (int i = 0; i < n; ++i) {
          sum[i] += mfp[i];
          h[int(floor(mfp[i] * double(n_bins_per_cell)))]++;
          const double log_mfp = log10(mfp[i]*PixSize_cMpc);
          const int i_logR = floor(iw_logR * (log_mfp - logR_min));
          hx[i_logR * n_xHII_bins + bx[i]]++;
          hT[i_logR * n_logT_bins + bT[i]]++;
          hD[i_logR * n_logD_bins + bD[i]]++;
        }
      }
      for (int i = 0; i < n; ++i) mfp_avgs[iy * Ngrid + iz_list[i]] = sum[i] / double(n_LOS);
    }
    #pragma omp critical
    {
      for (size_t i = 0; i < h.size(); ++i) mfp_hist[i] += h[i];
      for (size_t i = 0; i < hx.size(); ++i) mfp_hist_xHII[i] += hx[i];
      for (size_t i = 0; i < hT.size(); ++i) mfp_hist_logT[i] += hT[i];
      for (size_t i = 0; i < hD.size(); ++i) mfp_hist_logD[i] += hD[i];
    }
  }
}

static void compute_slabs(const myint first, const myint last) {
  for (myint ix = first; ix <= last; ++ix) {
    if (ix < checkpointed_slabs() || access(slab_file(ix).c_str(), F_OK) == 0) {
      cout << "slab " << ix + 1 << "/" << Ngrid << ": already done" << endl;
      continue;
    }
    std::fill(mfp_hist.begin(), mfp_hist.end(), 0LL);
    std::fill(mfp_hist_xHII.begin(), mfp_hist_xHII.end(), 0LL);
    std::fill(mfp_hist_logT.begin(), mfp_hist_logT.end(), 0LL);
    std::fill(mfp_hist_logD.begin(), mfp_hist_logD.end(), 0LL);
    const double t0 = omp_get_wtime();
    compute_slab_fast(ix);
    write_slab(ix);
    const double t1 = omp_get_wtime();
    cout << "slab " << ix + 1 << "/" << Ngrid << ": " << t1 - t0 << " s (wall " << t1 - t_wall0 << " s)" << endl;
  }
}

//! \brief Original and fast loop on every <every>-th row of a slab; all rays compared.
static void time_slab(const myint ix, const myint every) {
  const myint n_rows = (Ngrid + every - 1) / every;
  vector<double> A(n_rows * Ngrid * n_LOS), B(A.size());
  myint n_ion = 0;
  const double t0 = omp_get_wtime();
  #pragma omp parallel for schedule(dynamic, 1) reduction(+:n_ion)
  for (myint r = 0; r < n_rows; ++r)
    for (myint iz = 0; iz < Ngrid; ++iz) {
      const myint c = (ix * Ngrid + r * every) * Ngrid + iz;
      if (HII_Fraction[c] <= 0.5) continue;
      ++n_ion;
      for (int q = 0; q < n_LOS; ++q) A[(r * Ngrid + iz) * n_LOS + q] = calculate_mfp_LOS(c, q);
    }
  const double t1 = omp_get_wtime();
  #pragma omp parallel for schedule(dynamic, 1)
  for (myint r = 0; r < n_rows; ++r) {
    vector<int> iz_list;
    for (myint iz = 0; iz < Ngrid; ++iz)
      if (HII_Fraction[(ix * Ngrid + r * every) * Ngrid + iz] > 0.5) iz_list.push_back(int(iz));
    vector<double> mfp(iz_list.size());
    for (int q = 0; q < n_LOS && !iz_list.empty(); ++q) {
      const vector<double>& k = directions[q];
      pick(k[0], k[1], k[2])(ix, r * every, iz_list.data(), int(iz_list.size()), k[0], k[1], k[2], mfp.data());
      for (size_t i = 0; i < iz_list.size(); ++i) B[(r * Ngrid + iz_list[i]) * n_LOS + q] = mfp[i];
    }
  }
  const double t2 = omp_get_wtime();
  myint n_diff = 0, n_cap = 0;
  double path = 0.;
  for (size_t i = 0; i < A.size(); ++i) { n_diff += A[i] != B[i]; n_cap += A[i] >= l_max; path += A[i]; }
  const double rays = double(n_ion) * n_LOS;
  cout << "\nslab " << ix << ", " << n_rows << " of " << Ngrid << " rows, " << rays << " rays, mean length "
       << path / rays << " cells, " << 100. * n_cap / rays << "% at the cap"
       << "\noriginal loop " << t1 - t0 << " s, fast loop " << t2 - t1 << " s: " << (t1 - t0) / (t2 - t1) << " times faster"
       << "\nrays that differ: " << n_diff << endl;
  if (n_diff) error("the two loops differ");
}

int main(int argc, char** argv) {
  t_wall0 = omp_get_wtime();
  #pragma omp parallel
  #pragma omp single
  n_threads = omp_get_num_threads();

  executable = argv[0];
  const string mode = argc > 1 ? argv[1] : "";
  if (argc != 7 || (mode != "slabs" && mode != "time"))
    error("Usage: " + executable + " slabs <ren_dir> <slab_dir> <snap> <first> <last> | time <ren_dir> <slab_dir> <snap> <slab> <every>");
  ren_dir = argv[2];
  slab_dir = argv[3];
  snap_str = argv[4];
  snap = std::stoi(snap_str);
  if (snap < 0 || snap_str.length() > 3) error("bad snapshot number " + snap_str);
  snap_str = "_" + string(3 - snap_str.length(), '0') + snap_str;
  // needed also without a checkpoint: read_render_data() then takes the serial density sum of the checkpoint runs
  if (const char* e = getenv("MFP_CKPT_DIR")) ckpt_dir = e;
  if (ckpt_dir.empty()) error("set MFP_CKPT_DIR (the checkpoint directory of the single-node run; it may be empty)");

  read_header();
  initialize_healpix_directions(n_exp);
  const myint n_ck = checkpointed_slabs();
  cout << mode << " (fast loop), render " << snap << " of " << ren_dir << "\nNgrid = " << Ngrid << ", n_LOS = " << n_LOS
       << ", " << n_threads << " threads, slabs in " << slab_dir << ", checkpoint directory " << ckpt_dir
       << " (" << n_ck << " slabs)" << endl;
  const myint first = std::stoll(argv[5]), arg2 = std::stoll(argv[6]);

  if (mode == "slabs") {
    const myint last = std::min(arg2, Ngrid - 1);
    if (first < 0 || first > last) error("bad slab range");
    myint todo = 0;
    for (myint ix = std::max(first, n_ck); ix <= last; ++ix) todo += access(slab_file(ix).c_str(), F_OK) != 0;
    cout << "slabs " << first << "-" << last << " (0-based): " << todo << " to do" << endl;
    if (todo == 0) return 0;                 // before the fields are read
    read_render_data();
    calculate_gradients();
    make_safe_bits();
    setup_histograms(Ngrid2);
    compute_slabs(first, last);
  } else {
    if (first < 0 || first >= Ngrid || arg2 < 1) error("bad slab or step");
    read_render_data();
    calculate_gradients();
    make_safe_bits();
    time_slab(first, arg2);
  }
  cout << "\n" << mode << " finished, wall " << omp_get_wtime() - t_wall0 << " s" << endl;
  return 0;
}
