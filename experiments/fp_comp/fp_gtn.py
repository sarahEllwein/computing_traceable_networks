"""
fp_gtn.py — 4D Fokker-Planck equation, GTN-BB
=============================================

p_t = -div(mu p) + nu Lap p on the periodic domain [0,2pi)^4, Fourier
collocation with N points per axis, AB2 time stepping initialised by one
forward-Euler step. The dense solution is integrated alongside as the
reference.

Drift (divergence-free double vortex, frequency m = --drift-freq):
    mu0 =  sin(m x0) cos(m x2),  mu2 = -cos(m x0) sin(m x2)
    mu1 =  sin(m x1) cos(m x3),  mu3 = -cos(m x1) sin(m x3)
Since div(mu) = 0, -div(mu p) = -mu . grad p; the right-hand side is a sum of
8 terms, each a mode product on one or two axes.

Initial condition (comp_1, normalised to unit mass):
    p0 = exp(-4 (cos(x0-pi) + cos(x2-pi) - 0.5)^2 + 1.5 sin(x0-pi) sin(x2-pi))
         * exp(1.6 cos(x1-x3) + 1.2 cos(2 (x1+x3)))
         / ((2 pi)^4 mean)

GTN-BB is the 6-core barbell: physical cores x0..x3 and internal cores S4, S5,
triangles {x0,x2,S4} and {x1,x3,S5} joined by the edge (S4,S5), laid out on a
traceable path.
Each step forms the 8 terms, sums them with gtn_add and recompresses with
gtn_round at tolerance eps.

Outputs (results/<out-dir>/):
    gtn_results.csv   per step: t, DoF, relative L2 error vs dense, mass, step time
    gtn_ranks.csv     per step: every edge dimension
    gtn_marg_err.csv, gtn_marg_frames.mat   (x0,x2) and (x1,x3) marginals
    meta.json         parameters and run metadata
    snapshot.npz      resumable state (every --snap-every steps; --resume)
The run halts if the GTN DoF exceeds the dense size N^4.

CLI:
    python -u fp_gtn.py --out-dir <name> [--N 64] [--nu 0.1]
        [--drift-freq 1.0] [--dt 1e-4] [--n-steps 10000] [--eps 1e-8]
        [--print-every 100] [--frame-every 100] [--snap-every 500] [--resume]
        [--no-marginals] [--path <1-based core order>]
        [--dense-ref-write DIR | --dense-ref-read DIR] [--round-log]
"""
import sys, os, time, csv, json, argparse, signal, subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))   # package folder (gtn.py)
from gtn import (gtn_svd_ada, gtn_to_dense, gtn_add, gtn_round,
                 traceable_path, reorder_gtn, compute_df, rel_l2, gtn_ranks,
                 GtnDenseExceeded)

ap = argparse.ArgumentParser(description="4D Fokker-Planck equation, GTN-BB")
ap.add_argument("--N", type=int, default=64)
ap.add_argument("--nu", type=float, default=0.1)
ap.add_argument("--drift-freq", type=float, default=1.0,
                help="spatial frequency multiplier m in the double-vortex drift (sin/cos of m*x)")
ap.add_argument("--dt", type=float, default=1e-4)
ap.add_argument("--n-steps", type=int, default=10000)
ap.add_argument("--eps", type=float, default=1e-8)
ap.add_argument("--print-every", type=int, default=100)
ap.add_argument("--out-dir", type=str, required=True)
ap.add_argument("--marginals", action=argparse.BooleanOptionalAction, default=True,
                help="record the (x0,x2) and (x1,x3) marginals (default on)")
ap.add_argument("--marg-out", type=str, default=None,
                help="dir for marginal outputs (default: --out-dir)")
ap.add_argument("--frame-every", type=int, default=100)
ap.add_argument("--snap-every", type=int, default=500)
ap.add_argument("--resume", action="store_true")
# optional diagnostics (default off)
ap.add_argument("--dense-ref-write", type=str, default=None,
                help="dir: store the dense reference state every 100 steps (ud_<step>.mat)")
ap.add_argument("--dense-ref-read", type=str, default=None,
                help="dir: skip the dense integration and evaluate error/mass/marginals "
                     "against the cached dense states (every 100 steps + final step)")
ap.add_argument("--round-log", action="store_true",
                help="every 100 steps, record the relative error of the step's final "
                     "GTN-Round call, ||Y - round(Y)||_F/||Y||_F, computed densely")
ap.add_argument("--path", type=str, default=None,
                help="traceable path as 1-based core digits (e.g. 135624); "
                     "default: traceable_path")
args = ap.parse_args()
N, NU, DT, NSTEPS, EPS = args.N, args.nu, args.dt, args.n_steps, args.eps
MF = args.drift_freq
DENSE = N ** 4
CACHE_EVERY = 100
DWRITE = Path(args.dense_ref_write).resolve() if args.dense_ref_write else None
DREAD = Path(args.dense_ref_read).resolve() if args.dense_ref_read else None
if DWRITE is not None: DWRITE.mkdir(parents=True, exist_ok=True)
if DREAD is not None: assert DREAD.is_dir(), f"--dense-ref-read: {DREAD} not found"
ROUND_LOG = args.round_log
from scipy.io import savemat as _savemat, loadmat as _loadmat
H4 = (2.0 * np.pi / N) ** 4
H2 = (2.0 * np.pi / N) ** 2

out = Path(__file__).resolve().parent.parent.parent / "results" / args.out_dir
out.mkdir(parents=True, exist_ok=True)
mo = Path(__file__).resolve().parent.parent.parent / "results" / (args.marg_out or args.out_dir)
mo.mkdir(parents=True, exist_ok=True)

# ---- grid + Fourier 1st/2nd-derivative matrices ----
xj = 2 * np.pi * np.arange(N) / N
ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
sgn = (-1.0) ** (ii + jj)
xi, xg = np.meshgrid(xj, xj, indexing="ij")
safe = np.where(ii == jj, 1.0, xi - xg)
D = np.where(ii == jj, 0.0, sgn / (2 * np.tan(safe / 2)))
D2 = D @ D
SIN = np.diag(np.sin(MF * xj)); COS = np.diag(np.cos(MF * xj))

# ---- initial condition comp_1 (natural axis order), normalised to unit mass ----
g0, g1, g2, g3 = np.meshgrid(xj, xj, xj, xj, indexing="ij", sparse=True)
T0 = (np.exp(-4.0 * (np.cos(g0 - np.pi) + np.cos(g2 - np.pi) - 0.5) ** 2
             + 1.5 * np.sin(g0 - np.pi) * np.sin(g2 - np.pi))
      * np.exp(1.6 * np.cos(g1 - g3) + 1.2 * np.cos(2 * (g1 + g3))))
T0 = np.ascontiguousarray(T0)
T0 = T0 / ((2.0 * np.pi) ** 4 * T0.mean())        # unit-mass PDF

# ---- drift fields (constant in time), separable ----
MU0 =  np.sin(MF * g0) * np.cos(MF * g2)
MU1 =  np.sin(MF * g1) * np.cos(MF * g3)
MU2 = -np.cos(MF * g0) * np.sin(MF * g2)
MU3 = -np.cos(MF * g1) * np.sin(MF * g3)
DRIFT_TXT = (f"double-vortex (div-free), rotations in (x0,x2)&(x1,x3) planes:  "
             f"mu0= sin({MF:g} x0) cos({MF:g} x2),  mu2=-cos({MF:g} x0) sin({MF:g} x2),  "
             f"mu1= sin({MF:g} x1) cos({MF:g} x3),  mu3=-cos({MF:g} x1) sin({MF:g} x3)")

# ---- rank adjacency: 6-core barbell (physical x0..x3, internal S4, S5) ----
r = -1
rm_orig = np.array([
    [N, 1, r, 1, r, 1],
    [1, N, 1, r, 1, r],
    [r, 1, N, 1, r, 1],
    [1, r, 1, N, 1, r],
    [r, 1, r, 1, 1, r],
    [1, r, 1, r, r, 1]])
d = rm_orig.shape[0]
if args.path:
    path = [int(c) - 1 for c in args.path if c.strip()]
    assert sorted(path) == list(range(d)), f"--path {args.path} is not a permutation of 1..{d}"
    for a, b in zip(path[:-1], path[1:]):
        assert rm_orig[a, b] != 1, f"--path {args.path}: ({a},{b}) is not an edge"
else:
    path, _ = traceable_path(rm_orig)
rm = rm_orig[np.ix_(path, path)]
cidx = [path.index(v) for v in range(4)]
phys_old = [i for i in range(d) if rm_orig[i, i] != 1]
phys_new = [path.index(i) for i in phys_old]
# permutation taking the contraction output (physical cores in path order) to the
# natural x0..x3 order
G2NAT = tuple(int(x) for x in np.argsort(np.argsort(phys_new)))
EDGES = [(i, j) for i in range(d) for j in range(i + 1, d) if rm[i, j] != 1]
def _lab(v): return f"x{v}" if rm_orig[v, v] != 1 else f"S{v}"
EDGE_NAMES = [f"{_lab(path[i])}-{_lab(path[j])}" for (i, j) in EDGES]

def apM(u_, M, ax): return np.moveaxis(np.tensordot(M, u_, axes=([1], [ax])), 0, ax)
def apc(c, M, ax):  return np.moveaxis(np.tensordot(M, c, axes=([1], [ax])), 0, ax)

def F_dense(p):
    diff = NU * sum(apM(p, D2, k) for k in range(4))
    drift = (MU0 * apM(p, D, 0) + MU1 * apM(p, D, 1)
             + MU2 * apM(p, D, 2) + MU3 * apM(p, D, 3))
    return diff - drift

DRIFT = [
    (0, 2, (-SIN) @ D, COS),
    (2, 0, ( SIN) @ D, COS),
    (1, 3, (-SIN) @ D, COS),
    (3, 1, ( SIN) @ D, COS),
]

def F_tg(u_):
    terms = []
    for v in range(4):
        cs = [c.copy() for c in u_]
        cv = cidx[v]
        cs[cv] = apc(cs[cv], D2, cv); cs[0] = NU * cs[0]
        terms.append(cs)
    for sv, pv, Mself, Mpart in DRIFT:
        cs = [c.copy() for c in u_]
        cs[cidx[sv]] = apc(cs[cidx[sv]], Mself, cidx[sv])
        cs[cidx[pv]] = apc(cs[cidx[pv]], Mpart, cidx[pv])
        terms.append(cs)
    res = terms[0]
    for t_ in terms[1:]:
        res = gtn_round(gtn_add(res, t_, rm), rm, EPS)
    return res

def dense_of(u_): return gtn_to_dense(u_).transpose(G2NAT)
def _marg(p):     return p.sum(axis=(1, 3)) * H2, p.sum(axis=(0, 2)) * H2

try:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(out),
                            capture_output=True, text=True).stdout.strip() or None
except Exception:
    commit = None

rows, ranks_rows, marg_rows = [], [], []
frames = {"t": [], "m02_d": [], "m13_d": [], "m02_g": [], "m13_g": []}
snap_path, snap_prev = out / "snapshot.npz", out / "snapshot_prev.npz"
step0 = 0

if args.resume and snap_path.exists():
    z = np.load(snap_path)
    u = [z[f"c{i}"] for i in range(d)]
    kp = [z[f"k{i}"] for i in range(d)]
    ud, fp, step0 = z["ud"], z["fp"], int(z["step"])
    for fn, store in [("gtn_results.csv", rows), ("gtn_ranks.csv", ranks_rows)]:
        p = out / fn
        if p.exists():
            with open(p) as f:
                rd = list(csv.reader(f))[1:]
            store.extend([tuple(float(x) for x in row) for row in rd
                          if float(row[0]) <= step0 * DT + 1e-12])
    p = mo / "gtn_marg_err.csv"
    if p.exists():
        with open(p) as f:
            rd = list(csv.reader(f))[1:]
        marg_rows.extend([tuple(float(x) for x in row) for row in rd
                          if float(row[0]) <= step0 * DT + 1e-12])
    from scipy.io import loadmat
    mp = mo / "gtn_marg_frames.mat"
    if mp.exists():
        z2 = loadmat(str(mp))
        keep = z2["t"].ravel() <= step0 * DT + 1e-12
        frames["t"] = list(z2["t"].ravel()[keep])
        for k2, kk in [("m02_d", "m02_dense"), ("m13_d", "m13_dense"),
                       ("m02_g", "m02_gtn"), ("m13_g", "m13_gtn")]:
            frames[k2] = [z2[kk][i] for i in range(z2[kk].shape[0]) if keep[i]]
    print(f"[RESUME] from step {step0} (t={step0*DT:.4f}), dof={compute_df(u):,}", flush=True)
else:
    u0 = gtn_svd_ada(T0, rm_orig.copy(), EPS)
    u = reorder_gtn(u0, path)
    ud = T0.copy(); fp = None; kp = None
    if args.marginals:
        m02d, m13d = _marg(ud)
        frames["t"].append(0.0)
        frames["m02_d"].append(m02d); frames["m13_d"].append(m13d)
        frames["m02_g"].append(m02d.copy()); frames["m13_g"].append(m13d.copy())

print("=" * 76)
print(f"  4D Fokker-Planck  GTN-BB  (double-vortex drift, freq m={MF:g})")
print(f"  N={N} nu={NU} dt={DT:.1e} steps={NSTEPS} eps={EPS:.1e}  dense={DENSE:,}")
print(f"  [INIT] path={path} cidx={cidx} DOF={compute_df(u):,}"
      f"  recon={rel_l2(dense_of(u), ud):.2e}  mass={float(ud.sum()*H4):.6f}", flush=True)
print("=" * 76, flush=True)

round_rows = []
EDGE_ROLES = {EDGE_NAMES[n]: ("chord" if abs(i - j) > 1 else "path") for n, (i, j) in enumerate(EDGES)}

def flush(outcome):
    if ROUND_LOG:
        with open(out / "gtn_round_log.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "t", "round_rel_err", "eps", "ratio_err_over_eps"])
            w.writerows(round_rows)
    with open(out / "edge_roles.json", "w") as f:
        json.dump(EDGE_ROLES, f, indent=1)
    with open(out / "gtn_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "gtn_dof", "gtn_err", "gtn_mass", "gtn_step_time_s"])
        w.writerows(rows)
    with open(out / "gtn_ranks.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t"] + EDGE_NAMES); w.writerows(ranks_rows)
    if args.marginals:
        with open(mo / "gtn_marg_err.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["t", "gtn_err_x0x2", "gtn_err_x1x3"]); w.writerows(marg_rows)
        from scipy.io import savemat
        savemat(str(mo / "gtn_marg_frames.mat"), {
            "t": np.array(frames["t"]),
            "m02_dense": np.array(frames["m02_d"]), "m13_dense": np.array(frames["m13_d"]),
            "m02_gtn": np.array(frames["m02_g"]), "m13_gtn": np.array(frames["m13_g"]),
            "ic": "comp1", "N": N, "nu": NU, "dt": DT, "drift_freq": MF})
    meta = {
        "experiment": args.out_dir, "script": "fp_gtn.py",
        "method": "GTN-BB barbell, traceable path, gtn_add + gtn_round",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit, "outcome": outcome,
        "params": vars(args) | {"ic": "comp1", "path": path, "integrator": "AB2 (FE first step)"},
        "physics": {"diffusion_coeff_nu": NU, "advection_coeff": 1.0,
                    "drift_frequency_m": MF, "drift_term": DRIFT_TXT},
        "derived": {"dense_dof": DENSE, "grid_n": N},
        "files": {
            "gtn_results.csv": "t,gtn_dof,gtn_err,gtn_mass,gtn_step_time_s",
            "gtn_ranks.csv": "t + per-edge dimensions " + str(EDGE_NAMES),
            "gtn_marg_err.csv / gtn_marg_frames.mat": f"pairwise marginals (in {mo.name})",
            "snapshot.npz": "resumable checkpoint (rolling with snapshot_prev.npz)"},
        "steps_completed": len(rows), "halted": "halt" in outcome,
        "final_dof": int(rows[-1][1]) if rows else None,
        "final_err": float(rows[-1][3]) if rows else None,
    }
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

def save_snapshot(step):
    tmp = out / "snapshot_new.npz"
    np.savez_compressed(tmp, step=step, ud=ud, fp=(fp if fp is not None else np.zeros(0)),
                        **{f"c{i}": u[i] for i in range(d)},
                        **{f"k{i}": kp[i] for i in range(d)})
    if snap_path.exists():
        os.replace(snap_path, snap_prev)
    os.replace(tmp, snap_path)

def _on_signal(signum, frame_):
    name = signal.Signals(signum).name
    print(f"\n[SIGNAL {name}] flushing CSVs + snapshot before exit...", flush=True)
    flush(f"interrupted by {name}")
    if kp is not None:
        save_snapshot(len(rows))
    sys.exit(128 + signum)

signal.signal(signal.SIGTERM, _on_signal)
signal.signal(signal.SIGINT, _on_signal)

print(f"  {'step':>6} {'t':>9} {'gtn_dof':>9} {'rel_err':>9} {'mass':>8} {'s/step':>7}", flush=True)
halted = False
for s in range(step0 + 1, NSTEPS + 1):
    t0 = time.perf_counter()
    if DREAD is None:
        fd = F_dense(ud)
        ud = ud + DT * fd if s == 1 else ud + DT * (1.5 * fd - 0.5 * fp)
        fp = fd
        have_ref = True
        if DWRITE is not None and (s % CACHE_EVERY == 0 or s == NSTEPS):
            _savemat(str(DWRITE / f"ud_{s:06d}.mat"), {"ud": ud}, do_compression=False)
    else:
        have_ref = (s % CACHE_EVERY == 0 or s == NSTEPS)
        if have_ref:
            ud = _loadmat(str(DREAD / f"ud_{s:06d}.mat"))["ud"]
    try:
        kc = F_tg(u)
        if s == 1:
            inc = [c.copy() for c in kc]; inc[0] = DT * inc[0]
            u = gtn_round(gtn_add(u, inc, rm), rm, EPS)
        else:
            a1 = [c.copy() for c in kc]; a1[0] = 1.5 * DT * a1[0]
            a2 = [c.copy() for c in kp]; a2[0] = -0.5 * DT * a2[0]
            inner = gtn_round(gtn_add(a1, a2, rm), rm, EPS)
            Y = gtn_add(u, inner, rm)
            u = gtn_round(Y, rm, EPS)
            if ROUND_LOG and (s % CACHE_EVERY == 0 or s == NSTEPS):
                yd = dense_of(Y)
                rerr = rel_l2(dense_of(u), yd); del yd
                round_rows.append((s, s * DT, rerr, EPS, rerr / EPS))
        kp = kc
    except GtnDenseExceeded as e:
        print(f"  [STOP] {e}  at step {s} -- halting.", flush=True); halted = True; break
    dts = time.perf_counter() - t0
    dof = compute_df(u)
    recon = dense_of(u)
    err = rel_l2(recon, ud) if have_ref else float("nan")
    gmass = float(recon.sum() * H4)
    rows.append((s * DT, dof, err, gmass, dts))
    rk = gtn_ranks(u, rm)
    ranks_rows.append((s * DT,) + tuple(rk[e] for e in EDGES))
    if args.marginals and have_ref:
        m02d, m13d = _marg(ud); m02g, m13g = _marg(recon)
        marg_rows.append((s * DT,
                          float(np.linalg.norm(m02g - m02d) / np.linalg.norm(m02d)),
                          float(np.linalg.norm(m13g - m13d) / np.linalg.norm(m13d))))
        if s % args.frame_every == 0 or s == 1 or s == NSTEPS:
            frames["t"].append(s * DT)
            frames["m02_d"].append(m02d); frames["m13_d"].append(m13d)
            frames["m02_g"].append(m02g); frames["m13_g"].append(m13g)
    if s % args.print_every == 0 or s == 1 or s == NSTEPS:
        print(f"  {s:6d} {s*DT:9.2e} {dof:9,} {err:9.2e} {gmass:8.5f} {dts:7.3f}", flush=True)
        flush(f"running (through step {s})")
    if s % args.snap_every == 0:
        save_snapshot(s)
    if dof > DENSE:
        print(f"  [STOP] GTN DoF {dof:,} > dense {DENSE:,} at step {s} -- halting.", flush=True)
        halted = True; break

flush("halted" if halted else "completed")
if kp is not None:
    save_snapshot(len(rows))
print(f"\n  wrote {out}  (halted={halted}, steps={len(rows)}, "
      f"final_dof={rows[-1][1]:,} final_err={rows[-1][3]:.2e})" if rows else "no rows", flush=True)
