/*!
 * \file    lumina-mfp-split.cc
 *
 * One MFP render split over several nodes (user, 2026-12-21). The physics is lumina-mfp-hist-grid.cc itself, included
 * below unchanged: the same field reading, gradients, rays and output writer. That file must not be edited while jobs
 * or checkpoints of it are in use (its sha1 is checked). Every cell is independent and the histograms are integer
 * counts, so slabs computed by different jobs add up to exactly the output of one uninterrupted run.
 *
 *   <exe> slabs <ren_dir> <slab_dir> <snap> <first> <last>
 *       computes the x-slabs first..last (0-based, inclusive) and writes one file per slab,
 *       <slab_dir>/slab_NNN_IIII.hdf5 (mfp_avgs of the slab + its four histograms; a temporary file renamed into
 *       place). Slabs with a file, and slabs below the checkpoint of the single-node run (MFP_CKPT_DIR), are skipped,
 *       so a task that was killed is just submitted again.
 *   <exe> merge <ren_dir> <slab_dir> <snap> <out_dir>
 *       the checkpoint in MFP_CKPT_DIR (slabs 0..next_slab-1, if there is one) + one file for every other slab
 *       -> <out_dir>/mfp_NNN.hdf5, the same file the single-node program writes. Stops if a slab is missing, if a file
 *       was made from other inputs, or if the ray counts do not add up.
 *
 * Build: mfp/build_mfp_split.sh
 */

#define main lumina_mfp_single_node_main     // its main is not used here
#include "lumina-mfp-hist-grid.cc"
#undef main

static string slab_dir;

static string slab_file(const myint ix) {
  char buf[32];
  snprintf(buf, sizeof(buf), "_%04lld.hdf5", (long long)ix);
  return slab_dir + "/slab" + snap_str + buf;
}

//! \brief Array sizes, histogram ranges and input fingerprints: as in calculate_mfp_avgs() before its cell loop, and
//!        at the start of calculate_mfp_avgs_checkpointed(). n_avgs = cells of mfp_avgs to hold.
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

//! \brief Number of slabs in the checkpoint of the single-node run (0 = none). The full check is in the merge.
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

//! \brief One finished slab: a temporary file renamed into place.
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

//! \brief Add one slab file to the arrays of the whole box; stops if it was made from other inputs.
static void add_slab(const myint ix) {
  const string fin = slab_file(ix);
  hid_t f = H5Fopen(fin.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (f < 0) error("could not open " + fin + " (damaged: remove this file, then run the slabs step again)");
  const string sha = read_sha(f);
  if (sha != MFP_SRC_SHA) error(fin + " was written by build " + sha + ", this program includes " + string(MFP_SRC_SHA));
  auto same_ll = [&](const char* k, long long v) {
    const long long c = ck_get_ll(f, k);
    if (c != v) error(fin + ": " + string(k) + " = " + to_string(c) + ", expected " + to_string(v));
  };
  auto same_d = [&](const char* k, double v) {
    if (ck_get_d(f, k) != v) error(fin + ": " + string(k) + " differs from this run's inputs");
  };
  same_ll("slab", ix); same_ll("Ngrid", Ngrid); same_ll("snap", snap); same_ll("line", CKPT_LINE);
  same_ll("n_bins", n_bins); same_ll("n_LOS", n_LOS);
  same_ll("n_bins_per_cell", n_bins_per_cell); same_ll("n_loops_per_box", n_loops_per_box);
  same_d("logR_min", logR_min); same_d("logR_max", logR_max);
  same_d("logT_min", logT_min); same_d("logT_max", logT_max);
  same_d("logD_min", logD_min); same_d("logD_max", logD_max);
  same_d("fp_x", fp_x); same_d("fp_T", fp_T); same_d("fp_D", fp_D);
  ck_read_ds(f, "mfp_avgs", H5T_NATIVE_FLOAT, mfp_avgs.data() + ix * Ngrid2, hsize_t(Ngrid2));
  auto add = [&](const char* name, vector<long long>& h) {
    vector<long long> b(h.size());
    ck_read_ds(f, name, H5T_NATIVE_LLONG, b.data(), b.size());
    for (size_t i = 0; i < h.size(); ++i) h[i] += b[i];
  };
  add("mfp_hist", mfp_hist); add("mfp_hist_xHII", mfp_hist_xHII);
  add("mfp_hist_logT", mfp_hist_logT); add("mfp_hist_logD", mfp_hist_logD);
  H5Fclose(f);
}

static void compute_slabs(const myint first, const myint last) {
  const int chunk = int(Ngrid);              // one row of cells per dynamic chunk, as in the single-node program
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
    const myint i0 = ix * Ngrid2;
    #pragma omp parallel for schedule(dynamic, chunk)
    for (myint i = 0; i < Ngrid2; ++i)
      mfp_avgs[i] = calculate_mfp_avg(i0 + i);
    write_slab(ix);
    const double t1 = omp_get_wtime();
    cout << "slab " << ix + 1 << "/" << Ngrid << ": " << t1 - t0 << " s (wall " << t1 - t_wall0 << " s)" << endl;
  }
}

//! \brief Stop if a slab is neither in the checkpoint (slabs below next_slab) nor in a slab file.
static void check_missing(const myint next_slab) {
  myint missing = 0;
  for (myint ix = next_slab; ix < Ngrid; ++ix)
    if (access(slab_file(ix).c_str(), F_OK) != 0) {
      if (++missing <= 20) cout << "missing slab " << ix << " (" << slab_file(ix) << ")" << endl;
    }
  if (missing) error(to_string(missing) + " slabs missing: run the slabs step again");
}

static void merge_slabs() {
  const myint next_slab = read_checkpoint(); // slabs 0..next_slab-1 and their histograms, all inputs checked
  check_missing(next_slab);
  for (myint ix = next_slab; ix < Ngrid; ++ix) add_slab(ix);

  // every cell with x > 0.5 sends n_LOS rays, every other cell none and has mfp_avgs = 0
  myint n_ion = 0, n_bad = 0;
  #pragma omp parallel for reduction(+:n_ion,n_bad)
  for (myint i = 0; i < Ngrid3; ++i) {
    const bool ion = HII_Fraction[i] > 0.5;
    n_ion += ion;
    n_bad += ion != (mfp_avgs[i] > 0.f);
  }
  const vector<long long>* h[4] = {&mfp_hist, &mfp_hist_xHII, &mfp_hist_logT, &mfp_hist_logD};
  for (int k = 0; k < 4; ++k) {
    long long s = 0;
    for (long long v : *h[k]) s += v;
    if (s != (long long)n_ion * n_LOS)
      error("histogram " + to_string(k) + " has " + to_string(s) + " rays, expected " + to_string((long long)n_ion * n_LOS));
  }
  if (n_bad) error(to_string(n_bad) + " cells whose mfp_avgs does not match their ionized fraction");
  cout << "\nmerged: " << next_slab << " slabs from the checkpoint, " << Ngrid - next_slab
       << " slab files; " << n_ion << " ionized cells, ray counts add up" << endl;
}

int main(int argc, char** argv) {
  t_wall0 = omp_get_wtime();
  #pragma omp parallel
  #pragma omp single
  n_threads = omp_get_num_threads();

  executable = argv[0];
  const string mode = argc > 1 ? argv[1] : "";
  if (!((mode == "slabs" && argc == 7) || (mode == "merge" && argc == 6)))
    error("Usage: " + executable + " slabs <ren_dir> <slab_dir> <snap> <first> <last> | merge <ren_dir> <slab_dir> <snap> <out_dir>");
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
  cout << mode << ", render " << snap << " of " << ren_dir << "\nNgrid = " << Ngrid << ", n_LOS = " << n_LOS
       << ", " << n_threads << " threads, slabs in " << slab_dir << ", checkpoint directory " << ckpt_dir
       << " (" << checkpointed_slabs() << " slabs)" << endl;

  if (mode == "slabs") {
    const myint first = std::stoll(argv[5]), last = std::min((myint)std::stoll(argv[6]), Ngrid - 1);
    if (first < 0 || first > last) error("bad slab range");
    const myint n_ck = checkpointed_slabs();
    myint todo = 0;
    for (myint ix = std::max(first, n_ck); ix <= last; ++ix) todo += access(slab_file(ix).c_str(), F_OK) != 0;
    cout << "slabs " << first << "-" << last << " (0-based): " << todo << " to do" << endl;
    if (todo == 0) return 0;                 // before the fields are read
    read_render_data();
    calculate_gradients();
    setup_histograms(Ngrid2);
    compute_slabs(first, last);
  } else {
    out_dir = argv[5];
    check_missing(checkpointed_slabs());     // before the fields are read
    read_render_data();
    setup_histograms(Ngrid3);
    merge_slabs();
    write_data();
  }
  cout << "\n" << mode << " finished, wall " << omp_get_wtime() - t_wall0 << " s" << endl;
  return 0;
}
