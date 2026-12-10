// =============================================================================
//  advdiff.cpp  --  Parallel 2-D advection-diffusion pollutant dispersion (MPI)
//
//  Solves   dC/dt + div(u C) = D * laplacian(C) + S(x,y)      on [0,L] x [0,L]
//
//  C(x,y,t)  concentration (mass per unit area)
//  u(x,y,t)  prescribed wind field  (uniform part that can swing in time
//                                    + a divergence-free "eddy" part)
//  D         (turbulent) diffusion coefficient
//  S         emission source (continuous Gaussian-shaped release)
//
//  Numerics
//    * finite volumes on a uniform cell-centred grid
//    * first-order UPWIND for advection, 2nd-order CENTRAL for diffusion
//    * EXPLICIT forward-Euler in time  (stable when the CFL-type bound holds)
//    * conservative flux form  ->  total mass is conserved to round-off
//
//  Parallelism
//    * 2-D Cartesian domain decomposition (MPI_Cart_create)
//    * one layer of ghost cells ("halo") per sub-domain
//    * halo exchange with   comm=0 : blocking MPI_Sendrecv
//                           comm=1 : non-blocking Isend/Irecv, overlapped with
//                                    the computation of the interior cells
//    * MPI-IO (MPI_File_write_all + subarray file view) for parallel output
//
//  Two built-in cases
//    case=puff   Gaussian puff in uniform wind  -> has an exact solution, used
//                for validation / convergence studies
//    case=plume  continuous release in a swinging, eddying wind -> the demo
//
//  Usage:   mpirun -n 4 ./bin/advdiff case=plume N=512 nsnap=60 out=out/plume
//           (all parameters are key=value, see struct Params below)
// =============================================================================
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
static const double PI = 3.14159265358979323846;

// ----------------------------------------------------------------------------
//  Parameters
// ----------------------------------------------------------------------------
struct Params {
    std::string cas = "plume";  // puff | plume
    int nx = 512, ny = 512;     // global number of cells
    double L = 5000.0;          // domain edge length [m]
    double T = 1200.0;          // simulated time [s]
    long steps = 0;             // if >0: run exactly this many steps with dt=dt_max (benchmarks)
    double D = 15.0;            // diffusion coefficient [m^2/s]
    double safety = 0.9;        // safety factor on the stability limit

    // wind (plume case):  base wind  U0*(cos th, sin th),  th(t) = theta0 + dtheta*sin(2 pi t/Tsw)
    //                     plus a divergence-free eddy of amplitude A
    double U0 = 3.0, theta0 = 20.0, dtheta = 35.0, Tsw = 1200.0, A = 1.0;
    // wind (puff case): uniform
    double u = 4.0, v = 2.0;

    // plume source (positions as fractions of L)
    double xs = 0.15, ys = 0.30, Q = 1.0, sig_s = 40.0;
    // puff initial condition (positions as fractions of L)
    double x0 = 0.25, y0 = 0.30, sig0 = 50.0, M = 1.0;

    double thr = 5e-4;          // hazard threshold for the "affected area" diagnostic

    int px = 0, py = 0;         // processes in x / y (0 = let MPI decide)
    int overlap = 1;            // 0 = blocking halo exchange, 1 = overlapped non-blocking
    int nsnap = 0;              // number of snapshots (frames = nsnap+1)
    int final_out = 0;          // 1: write final field in double precision (final.bin)
    int quiet = 0;
    std::string out = "out";
};

static void apply_case_defaults(Params& p) {
    if (p.cas == "puff") {
        p.nx = p.ny = 256;
        p.L = 1000.0;
        p.T = 100.0;
        p.D = 10.0;
        p.u = 4.0;
        p.v = 2.0;
        p.A = 0.0;
        p.x0 = 0.25;
        p.y0 = 0.30;
        p.sig0 = 50.0;
        p.M = 1.0;
    }
}

static bool set_param(Params& p, const std::string& k, const std::string& v) {
    if (k == "case") p.cas = v;
    else if (k == "N") p.nx = p.ny = std::stoi(v);
    else if (k == "nx") p.nx = std::stoi(v);
    else if (k == "ny") p.ny = std::stoi(v);
    else if (k == "L") p.L = std::stod(v);
    else if (k == "T") p.T = std::stod(v);
    else if (k == "steps") p.steps = std::stol(v);
    else if (k == "D") p.D = std::stod(v);
    else if (k == "safety") p.safety = std::stod(v);
    else if (k == "U0") p.U0 = std::stod(v);
    else if (k == "theta0") p.theta0 = std::stod(v);
    else if (k == "dtheta") p.dtheta = std::stod(v);
    else if (k == "Tsw") p.Tsw = std::stod(v);
    else if (k == "A") p.A = std::stod(v);
    else if (k == "u") p.u = std::stod(v);
    else if (k == "v") p.v = std::stod(v);
    else if (k == "xs") p.xs = std::stod(v);
    else if (k == "ys") p.ys = std::stod(v);
    else if (k == "Q") p.Q = std::stod(v);
    else if (k == "sig_s") p.sig_s = std::stod(v);
    else if (k == "x0") p.x0 = std::stod(v);
    else if (k == "y0") p.y0 = std::stod(v);
    else if (k == "sig0") p.sig0 = std::stod(v);
    else if (k == "M") p.M = std::stod(v);
    else if (k == "thr") p.thr = std::stod(v);
    else if (k == "px") p.px = std::stoi(v);
    else if (k == "py") p.py = std::stoi(v);
    else if (k == "overlap") p.overlap = std::stoi(v);
    else if (k == "nsnap") p.nsnap = std::stoi(v);
    else if (k == "final") p.final_out = std::stoi(v);
    else if (k == "quiet") p.quiet = std::stoi(v);
    else if (k == "out") p.out = v;
    else return false;
    return true;
}

[[noreturn]] static void die(int rank, const std::string& msg) {
    if (rank == 0) std::fprintf(stderr, "advdiff: error: %s\n", msg.c_str());
    MPI_Abort(MPI_COMM_WORLD, 2);
    std::exit(2);
}

// block distribution of n cells over p processes: process c owns [off, off+len)
static void split1d(int n, int p, int c, int& len, int& off) {
    const int base = n / p, rem = n % p;
    len = base + (c < rem ? 1 : 0);
    off = c * base + std::min(c, rem);
}

// ----------------------------------------------------------------------------
//  Global diagnostics (collective)
// ----------------------------------------------------------------------------
struct Diag {
    double mass, cmax, cmin, area;
};

static Diag diagnostics(MPI_Comm comm, const std::vector<double>& c, int lnx, int lny, double dx,
                        double dy, double thr) {
    const size_t W = (size_t)lnx + 2;
    double s = 0.0, cnt = 0.0, mx = -1e300, mn = 1e300;
    for (int j = 1; j <= lny; ++j)
        for (int i = 1; i <= lnx; ++i) {
            const double v = c[(size_t)j * W + i];
            s += v;
            if (v > thr) cnt += 1.0;
            mx = std::max(mx, v);
            mn = std::min(mn, v);
        }
    double loc[2] = {s, cnt}, glob[2], gmx, gmn;
    MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(&mx, &gmx, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(&mn, &gmn, 1, MPI_DOUBLE, MPI_MIN, comm);
    return {glob[0] * dx * dy, gmx, gmn, glob[1] * dx * dy};
}

// ----------------------------------------------------------------------------
//  Parallel output with MPI-IO: every rank writes its block into one global
//  row-major file (ny rows of nx values, row index = y).
// ----------------------------------------------------------------------------
static void write_field(MPI_Comm comm, const std::string& path, const std::vector<double>& a, int lnx,
                        int lny, int gnx, int gny, int gx0, int gy0, bool dbl) {
    int gsz[2] = {gny, gnx}, sub[2] = {lny, lnx}, st[2] = {gy0, gx0};
    MPI_Datatype etype = dbl ? MPI_DOUBLE : MPI_FLOAT, ft;
    MPI_Type_create_subarray(2, gsz, sub, st, MPI_ORDER_C, etype, &ft);
    MPI_Type_commit(&ft);

    MPI_File fh;
    MPI_File_open(comm, path.c_str(), MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_size(fh, 0);
    MPI_File_set_view(fh, 0, etype, ft, "native", MPI_INFO_NULL);
    if (dbl) {
        // memory layout includes the halo -> describe the interior with a subarray type
        int msz[2] = {lny + 2, lnx + 2}, ms[2] = {lny, lnx}, mst[2] = {1, 1};
        MPI_Datatype mt;
        MPI_Type_create_subarray(2, msz, ms, mst, MPI_ORDER_C, MPI_DOUBLE, &mt);
        MPI_Type_commit(&mt);
        MPI_File_write_all(fh, a.data(), 1, mt, MPI_STATUS_IGNORE);
        MPI_Type_free(&mt);
    } else {
        std::vector<float> buf((size_t)lnx * lny);
        const size_t W = (size_t)lnx + 2;
        for (int j = 0; j < lny; ++j)
            for (int i = 0; i < lnx; ++i) buf[(size_t)j * lnx + i] = (float)a[(size_t)(j + 1) * W + (i + 1)];
        MPI_File_write_all(fh, buf.data(), lnx * lny, MPI_FLOAT, MPI_STATUS_IGNORE);
    }
    MPI_File_close(&fh);
    MPI_Type_free(&ft);
}

// ----------------------------------------------------------------------------
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int wrank, wsize;
    MPI_Comm_rank(MPI_COMM_WORLD, &wrank);
    MPI_Comm_size(MPI_COMM_WORLD, &wsize);

    // ---- parse command line (every rank parses the same arguments) ----------
    Params p;
    for (int a = 1; a < argc; ++a) {
        const char* eq = std::strchr(argv[a], '=');
        if (eq && std::string(argv[a], eq - argv[a]) == "case") p.cas = eq + 1;
    }
    if (p.cas != "puff" && p.cas != "plume") die(wrank, "case must be puff or plume");
    apply_case_defaults(p);
    for (int a = 1; a < argc; ++a) {
        const char* eq = std::strchr(argv[a], '=');
        if (!eq) die(wrank, std::string("argument not of the form key=value: ") + argv[a]);
        const std::string k(argv[a], eq - argv[a]), v(eq + 1);
        try {
            if (!set_param(p, k, v)) die(wrank, "unknown parameter '" + k + "'");
        } catch (const std::exception&) {
            die(wrank, "bad value for parameter '" + k + "': " + v);
        }
    }
    const bool puff = (p.cas == "puff");

    // ---- 2-D Cartesian process topology ------------------------------------
    int dims[2] = {p.py, p.px};  // dims[0] = processes along y (rows), dims[1] = along x (columns)
    if (MPI_Dims_create(wsize, 2, dims) != MPI_SUCCESS || dims[0] * dims[1] != wsize)
        die(wrank, "px*py does not match the number of MPI processes");
    int periods[2] = {0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, /*reorder=*/1, &cart);
    int rank, coords[2];
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 2, coords);
    int west, east, south, north;
    MPI_Cart_shift(cart, 1, 1, &west, &east);   // x-direction neighbours
    MPI_Cart_shift(cart, 0, 1, &south, &north);  // y-direction neighbours

    if (p.nx < dims[1] || p.ny < dims[0]) die(rank, "grid too small for this process layout");
    int lnx, lny, gx0, gy0;
    split1d(p.nx, dims[1], coords[1], lnx, gx0);
    split1d(p.ny, dims[0], coords[0], lny, gy0);

    const double dx = p.L / p.nx, dy = p.L / p.ny;
    const double idx = 1.0 / dx, idy = 1.0 / dy;
    const size_t W = (size_t)lnx + 2;  // row length including halo columns
    auto at = [&](int i, int j) { return (size_t)j * W + (size_t)i; };

    // ---- time step from the explicit-scheme stability bound ----------------
    //  |u|dt/dx + |v|dt/dy + 2 D dt (1/dx^2 + 1/dy^2)  <=  1
    const double Ux = puff ? std::fabs(p.u) : p.U0 + p.A;
    const double Uy = puff ? std::fabs(p.v) : p.U0 + p.A;
    const double rate = Ux * idx + Uy * idy + 2.0 * p.D * (idx * idx + idy * idy);
    const double dt_max = p.safety / rate;
    long nsteps;
    double dt;
    if (p.steps > 0) {
        nsteps = p.steps;
        dt = dt_max;
    } else {
        nsteps = (long)std::ceil(p.T / dt_max);
        dt = p.T / (double)nsteps;
    }
    const double T_eff = nsteps * dt;
    const int nsnap = (p.nsnap > nsteps) ? (int)nsteps : p.nsnap;

    // ---- fields -------------------------------------------------------------
    std::vector<double> c((size_t)W * (lny + 2), 0.0), cn((size_t)W * (lny + 2), 0.0);
    std::vector<double> us((size_t)(lnx + 1) * lny, 0.0);  // eddy u at x-faces
    std::vector<double> vs((size_t)lnx * (lny + 1), 0.0);  // eddy v at y-faces
    std::vector<double> S((size_t)lnx * lny, 0.0);         // source term

    // divergence-free eddy from a stream function  psi = (A L/pi) sin(pi x/L) sin(pi y/L)
    //    u' =  dpsi/dy =  A sin(pi x/L) cos(pi y/L)      (evaluated at x-faces)
    //    v' = -dpsi/dx = -A cos(pi x/L) sin(pi y/L)      (evaluated at y-faces)
    if (p.A != 0.0) {
        for (int j = 0; j < lny; ++j) {
            const double yc = (gy0 + j + 0.5) * dy, cy = std::cos(PI * yc / p.L);
            for (int f = 0; f <= lnx; ++f) {
                const double xf = (gx0 + f) * dx;
                us[(size_t)j * (lnx + 1) + f] = p.A * std::sin(PI * xf / p.L) * cy;
            }
        }
        for (int jf = 0; jf <= lny; ++jf) {
            const double yf = (gy0 + jf) * dy, sy = std::sin(PI * yf / p.L);
            for (int i = 0; i < lnx; ++i) {
                const double xc = (gx0 + i + 0.5) * dx;
                vs[(size_t)jf * lnx + i] = -p.A * std::cos(PI * xc / p.L) * sy;
            }
        }
    }

    if (puff) {
        const double xc0 = p.x0 * p.L, yc0 = p.y0 * p.L, s2 = p.sig0 * p.sig0;
        for (int j = 1; j <= lny; ++j)
            for (int i = 1; i <= lnx; ++i) {
                const double x = (gx0 + i - 1 + 0.5) * dx, y = (gy0 + j - 1 + 0.5) * dy;
                const double r2 = (x - xc0) * (x - xc0) + (y - yc0) * (y - yc0);
                c[at(i, j)] = p.M / (2.0 * PI * s2) * std::exp(-r2 / (2.0 * s2));
            }
    } else {
        // Gaussian-shaped footprint, normalised so that sum(S)*dx*dy == Q exactly
        const double xs = p.xs * p.L, ys = p.ys * p.L, s2 = p.sig_s * p.sig_s;
        double sum = 0.0;
        for (int j = 0; j < lny; ++j)
            for (int i = 0; i < lnx; ++i) {
                const double x = (gx0 + i + 0.5) * dx, y = (gy0 + j + 0.5) * dy;
                const double r2 = (x - xs) * (x - xs) + (y - ys) * (y - ys);
                const double g = std::exp(-r2 / (2.0 * s2));
                S[(size_t)j * lnx + i] = g;
                sum += g;
            }
        double gsum;
        MPI_Allreduce(&sum, &gsum, 1, MPI_DOUBLE, MPI_SUM, cart);
        const double norm = p.Q / (gsum * dx * dy);
        for (auto& s : S) s *= norm;
    }

    // base (spatially uniform) wind at time t
    auto base_wind = [&](double t, double& bx, double& by) {
        if (puff) {
            bx = p.u;
            by = p.v;
        } else {
            const double th = (p.theta0 + p.dtheta * std::sin(2.0 * PI * t / p.Tsw)) * PI / 180.0;
            bx = p.U0 * std::cos(th);
            by = p.U0 * std::sin(th);
        }
    };

    // ---- communication helpers ---------------------------------------------
    MPI_Datatype coltype;  // one column of the local block (stride = row length)
    MPI_Type_vector(lny, 1, (int)W, MPI_DOUBLE, &coltype);
    MPI_Type_commit(&coltype);

    // blocking exchange: four MPI_Sendrecv calls (MPI_PROC_NULL at the physical boundary)
    auto halo_blocking = [&](std::vector<double>& a) {
        double* d = a.data();
        MPI_Sendrecv(&d[at(1, 1)], 1, coltype, west, 0, &d[at(lnx + 1, 1)], 1, coltype, east, 0, cart,
                     MPI_STATUS_IGNORE);
        MPI_Sendrecv(&d[at(lnx, 1)], 1, coltype, east, 1, &d[at(0, 1)], 1, coltype, west, 1, cart,
                     MPI_STATUS_IGNORE);
        MPI_Sendrecv(&d[at(1, lny)], lnx, MPI_DOUBLE, north, 2, &d[at(1, 0)], lnx, MPI_DOUBLE, south, 2,
                     cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&d[at(1, 1)], lnx, MPI_DOUBLE, south, 3, &d[at(1, lny + 1)], lnx, MPI_DOUBLE, north,
                     3, cart, MPI_STATUS_IGNORE);
    };
    // non-blocking exchange: post all receives and sends, return the requests
    auto halo_post = [&](std::vector<double>& a, MPI_Request* rq) {
        double* d = a.data();
        MPI_Irecv(&d[at(lnx + 1, 1)], 1, coltype, east, 0, cart, &rq[0]);
        MPI_Irecv(&d[at(0, 1)], 1, coltype, west, 1, cart, &rq[1]);
        MPI_Irecv(&d[at(1, 0)], lnx, MPI_DOUBLE, south, 2, cart, &rq[2]);
        MPI_Irecv(&d[at(1, lny + 1)], lnx, MPI_DOUBLE, north, 3, cart, &rq[3]);
        MPI_Isend(&d[at(1, 1)], 1, coltype, west, 0, cart, &rq[4]);
        MPI_Isend(&d[at(lnx, 1)], 1, coltype, east, 1, cart, &rq[5]);
        MPI_Isend(&d[at(1, lny)], lnx, MPI_DOUBLE, north, 2, cart, &rq[6]);
        MPI_Isend(&d[at(1, 1)], lnx, MPI_DOUBLE, south, 3, cart, &rq[7]);
    };

    // ---- the numerical kernel: update cells i0..i1, j0..j1 (local, 1-based) --
    double bx = 0.0, by = 0.0;
    auto update = [&](int i0, int i1, int j0, int j1) {
        for (int j = j0; j <= j1; ++j) {
            const double* cr = &c[(size_t)j * W];
            const double* cu = &c[(size_t)(j + 1) * W];
            const double* cd = &c[(size_t)(j - 1) * W];
            double* nr = &cn[(size_t)j * W];
            const double* usr = &us[(size_t)(j - 1) * (lnx + 1)];
            const double* vsn = &vs[(size_t)j * lnx];
            const double* vss = &vs[(size_t)(j - 1) * lnx];
            const double* sr = &S[(size_t)(j - 1) * lnx];
            for (int i = i0; i <= i1; ++i) {
                const double cc = cr[i], ce = cr[i + 1], cw = cr[i - 1], cN = cu[i], cS = cd[i];
                const double ue = bx + usr[i], uw = bx + usr[i - 1];
                const double vn = by + vsn[i - 1], vso = by + vss[i - 1];
                // face fluxes = upwind advection - central diffusion
                const double Fe = std::max(ue, 0.0) * cc + std::min(ue, 0.0) * ce - p.D * (ce - cc) * idx;
                const double Fw = std::max(uw, 0.0) * cw + std::min(uw, 0.0) * cc - p.D * (cc - cw) * idx;
                const double Fn = std::max(vn, 0.0) * cc + std::min(vn, 0.0) * cN - p.D * (cN - cc) * idy;
                const double Fs = std::max(vso, 0.0) * cS + std::min(vso, 0.0) * cc - p.D * (cc - cS) * idy;
                nr[i] = cc - dt * ((Fe - Fw) * idx + (Fn - Fs) * idy) + dt * sr[i - 1];
            }
        }
    };
    auto update_ring = [&]() {  // cells that touch the halo
        update(1, lnx, 1, 1);
        if (lny > 1) update(1, lnx, lny, lny);
        if (lny > 2) {
            update(1, 1, 2, lny - 1);
            if (lnx > 1) update(lnx, lnx, 2, lny - 1);
        }
    };

    // ---- output bookkeeping -------------------------------------------------
    if (rank == 0) {
        fs::create_directories(p.out);
        FILE* m = std::fopen((p.out + "/meta.txt").c_str(), "w");
        std::fprintf(m,
                     "case=%s\nnx=%d\nny=%d\nL=%.10g\nT=%.10g\ndt=%.10g\nnsteps=%ld\nnsnap=%d\nD=%.10g\n"
                     "U0=%.10g\ntheta0=%.10g\ndtheta=%.10g\nTsw=%.10g\nA=%.10g\nu=%.10g\nv=%.10g\n"
                     "xs=%.10g\nys=%.10g\nQ=%.10g\nsig_s=%.10g\nx0=%.10g\ny0=%.10g\nsig0=%.10g\nM=%.10g\n"
                     "thr=%.10g\nprocs=%d\npy=%d\npx=%d\n",
                     p.cas.c_str(), p.nx, p.ny, p.L, T_eff, dt, nsteps, nsnap, p.D, p.U0, p.theta0, p.dtheta,
                     p.Tsw, p.A, p.u, p.v, p.xs, p.ys, p.Q, p.sig_s, p.x0, p.y0, p.sig0, p.M, p.thr, wsize,
                     dims[0], dims[1]);
        std::fclose(m);
    }
    MPI_Barrier(cart);
    FILE* series = nullptr;
    if (rank == 0) {
        series = std::fopen((p.out + "/series.csv").c_str(), "w");
        std::fprintf(series, "frame,step,t,mass,mass_expected,cmax,cmin,hazard_area\n");
    }
    std::vector<long> snapStep;
    for (int k = 0; k <= nsnap && nsnap > 0; ++k) snapStep.push_back((long)std::llround((double)k * nsteps / nsnap));
    size_t nextSnap = 0;
    double t_io = 0.0, t_diag = 0.0;

    auto expected_mass = [&](double t) { return puff ? p.M : p.Q * t; };
    auto snapshot = [&](long step, double t) {
        const double d0 = MPI_Wtime();
        const Diag dg = diagnostics(cart, c, lnx, lny, dx, dy, p.thr);
        t_diag += MPI_Wtime() - d0;
        const double i0 = MPI_Wtime();
        char name[512];
        std::snprintf(name, sizeof name, "%s/snap_%04d.bin", p.out.c_str(), (int)nextSnap);
        write_field(cart, name, c, lnx, lny, p.nx, p.ny, gx0, gy0, /*dbl=*/false);
        t_io += MPI_Wtime() - i0;
        if (rank == 0) {
            std::fprintf(series, "%d,%ld,%.8g,%.12g,%.12g,%.8g,%.8g,%.8g\n", (int)nextSnap, step, t, dg.mass,
                         expected_mass(t), dg.cmax, dg.cmin, dg.area);
            std::fflush(series);
            if (!p.quiet)
                std::printf("  frame %3d/%d  step %6ld  t=%8.2f s  mass=%.6g  cmax=%.4g  area>thr=%.4g m^2\n",
                            (int)nextSnap, nsnap, step, t, dg.mass, dg.cmax, dg.area);
            std::fflush(stdout);  // lets the web UI show live progress through a pipe
        }
        ++nextSnap;
    };

    const Diag d_init = diagnostics(cart, c, lnx, lny, dx, dy, p.thr);

    if (rank == 0 && !p.quiet) {
        std::printf("advdiff  case=%s  grid=%dx%d  dx=%.3g m  procs=%d (%dx%d, y x x)  local(rank0)=%dx%d\n",
                    p.cas.c_str(), p.nx, p.ny, dx, wsize, dims[0], dims[1], lnx, lny);
        std::printf("         dt=%.4g s (limit %.4g)  steps=%ld  T=%.4g s  halo=%s\n", dt, dt_max, nsteps, T_eff,
                    p.overlap ? "non-blocking+overlap" : "blocking Sendrecv");
    }

    // =========================== time loop ====================================
    MPI_Barrier(cart);
    const double t_start = MPI_Wtime();
    double t_comp = 0.0, t_comm = 0.0;
    if (nsnap > 0) {
        while (nextSnap < snapStep.size() && snapStep[nextSnap] == 0) snapshot(0, 0.0);
    }

    for (long step = 1; step <= nsteps; ++step) {
        const double t = (double)(step - 1) * dt;  // explicit Euler: wind at the start of the step
        base_wind(t, bx, by);

        if (!p.overlap) {
            const double a0 = MPI_Wtime();
            halo_blocking(c);
            const double a1 = MPI_Wtime();
            update(1, lnx, 1, lny);
            const double a2 = MPI_Wtime();
            t_comm += a1 - a0;
            t_comp += a2 - a1;
        } else {
            MPI_Request rq[8];
            const double a0 = MPI_Wtime();
            halo_post(c, rq);
            const double a1 = MPI_Wtime();
            update(2, lnx - 1, 2, lny - 1);  // interior cells need no halo -> overlap with messages
            const double a2 = MPI_Wtime();
            MPI_Waitall(8, rq, MPI_STATUSES_IGNORE);
            const double a3 = MPI_Wtime();
            update_ring();
            const double a4 = MPI_Wtime();
            t_comm += (a1 - a0) + (a3 - a2);
            t_comp += (a2 - a1) + (a4 - a3);
        }
        c.swap(cn);  // ghost cells of both arrays stay 0 at physical boundaries (clean-air Dirichlet)

        if (nsnap > 0)
            while (nextSnap < snapStep.size() && snapStep[nextSnap] == step) snapshot(step, step * dt);
    }
    MPI_Barrier(cart);
    const double t_end = MPI_Wtime();

    // ---- final diagnostics ---------------------------------------------------
    const Diag d_end = diagnostics(cart, c, lnx, lny, dx, dy, p.thr);
    if (p.final_out) write_field(cart, p.out + "/final.bin", c, lnx, lny, p.nx, p.ny, gx0, gy0, /*dbl=*/true);

    double relL2 = 0.0, relLinf = 0.0, peak_ratio = 0.0;
    if (puff) {  // compare with the exact Gaussian solution
        const double sig2 = p.sig0 * p.sig0 + 2.0 * p.D * T_eff;
        const double xc = p.x0 * p.L + p.u * T_eff, yc = p.y0 * p.L + p.v * T_eff;
        double e2 = 0.0, x2 = 0.0, emax = 0.0, xmax = 0.0;
        for (int j = 1; j <= lny; ++j)
            for (int i = 1; i <= lnx; ++i) {
                const double x = (gx0 + i - 1 + 0.5) * dx, y = (gy0 + j - 1 + 0.5) * dy;
                const double ex = p.M / (2.0 * PI * sig2) * std::exp(-((x - xc) * (x - xc) + (y - yc) * (y - yc)) / (2.0 * sig2));
                const double e = c[at(i, j)] - ex;
                e2 += e * e;
                x2 += ex * ex;
                emax = std::max(emax, std::fabs(e));
                xmax = std::max(xmax, ex);
            }
        double loc[2] = {e2, x2}, glob[2], lm[2] = {emax, xmax}, gm[2];
        MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, cart);
        MPI_Allreduce(lm, gm, 2, MPI_DOUBLE, MPI_MAX, cart);
        relL2 = std::sqrt(glob[0] / glob[1]);
        relLinf = gm[0] / gm[1];
        peak_ratio = d_end.cmax / gm[1];
    }

    // ---- timing / communication volume statistics ---------------------------
    const double wall_loc = (t_end - t_start) - t_io - t_diag;
    double wall, comp, comm, tsum[2] = {t_comp, t_comm}, tavg[2];
    MPI_Reduce(&wall_loc, &wall, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    MPI_Reduce(&t_comp, &comp, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    MPI_Reduce(&t_comm, &comm, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    MPI_Reduce(tsum, tavg, 2, MPI_DOUBLE, MPI_SUM, 0, cart);
    const double halo_loc = 8.0 * ((west != MPI_PROC_NULL ? lny : 0) + (east != MPI_PROC_NULL ? lny : 0) +
                                   (north != MPI_PROC_NULL ? lnx : 0) + (south != MPI_PROC_NULL ? lnx : 0));
    double halo_max;
    MPI_Reduce(&halo_loc, &halo_max, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    if (rank == 0) {
        if (series) std::fclose(series);
        const double updates = (double)p.nx * p.ny * (double)nsteps;
        std::printf(
            "RESULT case=%s P=%d py=%d px=%d nx=%d ny=%d steps=%ld dt=%.10g T=%.10g overlap=%d wall=%.6f "
            "t_comp=%.6f t_comm=%.6f t_comm_avg=%.6f Mupd_s=%.4f halo_B=%.0f mass0=%.12g mass=%.12g "
            "cmax=%.10g cmin=%.10g area=%.8g relL2=%.8g relLinf=%.8g peak_ratio=%.8g\n",
            p.cas.c_str(), wsize, dims[0], dims[1], p.nx, p.ny, nsteps, dt, T_eff, p.overlap, wall, comp, comm,
            tavg[1] / wsize, updates / wall / 1e6, halo_max, d_init.mass, d_end.mass, d_end.cmax, d_end.cmin,
            d_end.area, relL2, relLinf, peak_ratio);
    }

    MPI_Type_free(&coltype);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
