"""
diffusion_gtn.py — 4D heat equation, GTN-BB
===========================================

u_t = nu Lap u on the periodic domain [0,2pi)^4, Fourier collocation with N
points per axis, AB2 time stepping initialised by one forward-Euler step.
The dense solution is integrated alongside as the reference.

Initial condition (comp_1):
    u0 = exp(-4 (cos(x0-pi) + cos(x2-pi) - 0.5)^2 + 1.5 sin(x0-pi) sin(x2-pi))
         * exp(1.6 cos(x1-x3) + 1.2 cos(2 (x1+x3)))

GTN-BB is the 6-core barbell: physical cores x0..x3 and internal cores S4, S5,
triangles {x0,x2,S4} and {x1,x3,S5} joined by the edge (S4,S5), laid out on a
traceable path.
Each step applies the Laplacian term by term, sums the terms with gtn_add and
recompresses with gtn_round at tolerance eps.

Outputs (results/<out-dir>/):
    gtn_results.csv   per step: t, DoF, relative L2 error vs dense, step time
    gtn_ranks.csv     per step: every edge dimension
    gtn_marg_err.csv, gtn_marg_frames.mat   (x0,x2) and (x1,x3) marginals
    meta.json         parameters and run metadata
    snapshot.npz      resumable state (every --snap-every steps; --resume)
The run halts if the GTN DoF exceeds the dense size N^4.

CLI:
    python -u diffusion_gtn.py --out-dir <name> [--N 64] [--nu 1.0] [--dt 1e-4]
        [--n-steps 10000] [--eps 1e-8] [--print-every 100] [--frame-every 100]
        [--snap-every 500] [--resume] [--no-marginals] [--path <1-based core order>]
"""
import sys, os, time, csv, json, argparse, signal, subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))   # package folder (gtn.py)
from gtn import (gtn_svd_ada, gtn_to_dense, gtn_add, gtn_round,
                 traceable_path, reorder_gtn, compute_df, rel_l2, gtn_ranks,
                 GtnDenseExceeded)

ap = argparse.ArgumentParser(description="4D heat equation, GTN-BB")
ap.add_argument("--N", type=int, default=64)
ap.add_argument("--nu", type=float, default=1.0)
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
ap.add_argument("--path", type=str, default=None,
                help="traceable path as 1-based core digits (e.g. 135624); "
                     "default: traceable_path")
args = ap.parse_args()
N, NU, DT, NSTEPS, EPS = args.N, args.nu, args.dt, args.n_steps, args.eps
DENSE = N ** 4
H2 = (2.0 * np.pi / N) ** 2

out = Path(__file__).resolve().parent.parent.parent / "results" / args.out_dir
out.mkdir(parents=True, exist_ok=True)
mo = Path(__file__).resolve().parent.parent.parent / "results" / (args.marg_out or args.out_dir)
mo.mkdir(parents=True, exist_ok=True)

# ---- grid + Fourier 2nd-derivative matrix ----
xj = 2 * np.pi * np.arange(N) / N
ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
sgn = (-1.0) ** (ii + jj)
xi, xg = np.meshgrid(xj, xj, indexing="ij")
safe = np.where(ii == jj, 1.0, xi - xg)
D = np.where(ii == jj, 0.0, sgn / (2 * np.tan(safe / 2)))
D2 = D @ D

# ---- IC ----
g0, g1, g2, g3 = np.meshgrid(xj, xj, xj, xj, indexing="ij", sparse=True)
A = np.cos(g0 - g2); B = np.sin(g1 - g3)
T0 = (np.exp(-4.0 * (np.cos(g0 - np.pi) + np.cos(g2 - np.pi) - 0.5) ** 2
                 + 1.5 * np.sin(g0 - np.pi) * np.sin(g2 - np.pi))
          * np.exp(1.6 * np.cos(g1 - g3) + 1.2 * np.cos(2 * (g1 + g3))))
T0 = np.ascontiguousarray(T0); del A, B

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
PHYS = [k for k in range(d) if rm[k, k] != 1]
phys_old = [i for i in range(d) if rm_orig[i, i] != 1]
phys_new = [path.index(i) for i in phys_old]
G2NAT = tuple(int(x) for x in np.argsort(np.argsort(phys_new)))  # contraction output -> natural x0..x3 order
EDGES = [(i, j) for i in range(d) for j in range(i + 1, d) if rm[i, j] != 1]
def _lab(v): return f"x{v}" if rm_orig[v, v] != 1 else f"S{v}"
EDGE_NAMES = [f"{_lab(path[i])}-{_lab(path[j])}" for (i, j) in EDGES]

def apM(u_, M, ax): return np.moveaxis(np.tensordot(M, u_, axes=([1], [ax])), 0, ax)
def apc(c, M, ax):  return np.moveaxis(np.tensordot(M, c, axes=([1], [ax])), 0, ax)
def F_dense(u_):    return NU * sum(apM(u_, D2, k) for k in range(4))

def F_tg(u_):
    terms = []
    for p in PHYS:
        cs = [c.copy() for c in u_]
        cs[p] = apc(cs[p], D2, p); cs[0] = NU * cs[0]
        terms.append(cs)
    res = terms[0]
    for t in terms[1:]:
        res = gtn_round(gtn_add(res, t, rm), rm, EPS)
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

print("=" * 72)
print(f"  4D heat equation  GTN-BB  (initial condition comp_1)")
print(f"  N={N} nu={NU} dt={DT:.1e} steps={NSTEPS} eps={EPS:.1e}  dense={DENSE:,}")
print(f"  [INIT] path={path} DOF={compute_df(u):,}"
      f"  recon={rel_l2(dense_of(u), ud):.2e}", flush=True)
print("=" * 72, flush=True)

def flush(outcome):
    with open(out / "gtn_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "gtn_dof", "gtn_err", "gtn_step_time_s"])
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
            "ic": "comp1", "N": N, "nu": NU, "dt": DT})
    meta = {
        "experiment": args.out_dir, "script": "diffusion_gtn.py",
        "method": "GTN-BB barbell, traceable path, gtn_add + gtn_round",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit, "outcome": outcome,
        "params": vars(args) | {"path": path, "integrator": "AB2 (FE first step)"},
        "physics": {"pde": "u_t = nu * Laplacian(u), periodic [0,2pi)^4",
                    "diffusion_coeff_nu": NU, "advection_coeff": 0.0,
                    "drift_frequency_m": None, "drift_term": "none (pure diffusion)"},
        "derived": {"dense_dof": DENSE, "grid_n": N},
        "files": {
            "gtn_results.csv": "t,gtn_dof,gtn_err,gtn_step_time_s",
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
    np.savez_compressed(tmp, step=step, ud=ud, fp=fp,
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

print(f"  {'step':>5} {'t':>9} {'gtn_dof':>9} {'rel_err':>9} {'s/step':>7}", flush=True)
halted = False
for s in range(step0 + 1, NSTEPS + 1):
    t0 = time.perf_counter()
    fd = F_dense(ud)
    ud = ud + DT * fd if s == 1 else ud + DT * (1.5 * fd - 0.5 * fp)
    fp = fd
    try:
        kc = F_tg(u)
        if s == 1:
            inc = [c.copy() for c in kc]; inc[0] = DT * inc[0]
            u = gtn_round(gtn_add(u, inc, rm), rm, EPS)
        else:
            a1 = [c.copy() for c in kc]; a1[0] = 1.5 * DT * a1[0]
            a2 = [c.copy() for c in kp]; a2[0] = -0.5 * DT * a2[0]
            inner = gtn_round(gtn_add(a1, a2, rm), rm, EPS)
            u = gtn_round(gtn_add(u, inner, rm), rm, EPS)
        kp = kc
    except GtnDenseExceeded as e:
        print(f"  [STOP] {e}  at step {s} -- halting.", flush=True); halted = True; break
    dts = time.perf_counter() - t0
    dof = compute_df(u)
    recon = dense_of(u)
    err = rel_l2(recon, ud)
    rows.append((s * DT, dof, err, dts))
    rk = gtn_ranks(u, rm)
    ranks_rows.append((s * DT,) + tuple(rk[e] for e in EDGES))
    if args.marginals:
        m02d, m13d = _marg(ud); m02g, m13g = _marg(recon)
        marg_rows.append((s * DT,
                          float(np.linalg.norm(m02g - m02d) / np.linalg.norm(m02d)),
                          float(np.linalg.norm(m13g - m13d) / np.linalg.norm(m13d))))
        if s % args.frame_every == 0 or s == 1 or s == NSTEPS:
            frames["t"].append(s * DT)
            frames["m02_d"].append(m02d); frames["m13_d"].append(m13d)
            frames["m02_g"].append(m02g); frames["m13_g"].append(m13g)
    if s % args.print_every == 0 or s == 1 or s == NSTEPS:
        print(f"  {s:5d} {s*DT:9.2e} {dof:9,} {err:9.2e} {dts:7.3f}", flush=True)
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
