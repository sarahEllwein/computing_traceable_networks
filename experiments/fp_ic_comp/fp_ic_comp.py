"""
fp_ic_comp.py — 4D static decomposition of the Fokker-Planck initial condition
==============================================================================

Decomposes the fp_comp initial condition on the periodic grid x_j = 2*pi*k/N
for a sweep of tolerances eps and records, per eps, the decomposition time,
the storage DoF and the relative L2 reconstruction error. GTN-BB is
decomposed with gtn_svd_ada, FCTN with fctn_svd.

    f  = exp(-4 (cos(x0-pi) + cos(x2-pi) - 0.5)^2 + 1.5 sin(x0-pi) sin(x2-pi))
         * exp(1.6 cos(x1-x3) + 1.2 cos(2 (x1+x3)))
    T0 = f / ((2 pi)^4 mean f)                    (unit mass)

Topologies (rank adjacency matrices):
    GTN-BB  rm_barbell4 : 6 cores; physical x0..x3, internal S4, S5;
                          triangles {x0,x2,S4} and {x1,x3,S5}, edge (S4,S5)
                          (the adjacency used by diffusion_comp and fp_comp)
    FCTN    rm_fctn4    : complete graph K4 on the four physical cores (fctn_svd)

Outputs (results/<out-dir>/):
    gtn_results.csv      GTN-BB      (eps,time_s,dof,rel_err,ranks)
    fctn_results.csv     FCTN
    metadata.json        parameters and function definition

Companions: fp_ic_comp_tt.m (TT), fp_ic_comp_ht.m (HT),
            ../../plotters/plot_fp_ic_comp.m

time_s covers the decomposition only.

CLI:
    python -u fp_ic_comp.py [--N 64] [--eps 1e-4 1e-6 1e-8 1e-10]
        [--out-dir fp_ic_comp] [--topo BB|FCTN|both]
"""

from __future__ import annotations

import argparse
import csv as _csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import numpy.linalg as la

# this script lives in experiments/<exp>/ ; the package folder (with gtn.py) is 3 levels up
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from gtn import gtn_svd_ada, fctn_svd, gtn_to_dense, compute_df, rel_l2

parser = argparse.ArgumentParser(description="4D static eps-sweep on the Fokker-Planck IC.")
parser.add_argument("--N", type=int, default=64)
parser.add_argument("--eps", type=float, nargs="+",
                    default=[1e-4, 1e-6, 1e-8, 1e-10])
parser.add_argument("--out-dir", type=str, default="fp_ic_comp")
parser.add_argument("--topo", choices=["BB", "FCTN", "both"], default="both",
                    help="which GTN topology to run: barbell (BB), fully-connected (FCTN), or both")
args = parser.parse_args()

N = args.N
EPS_VALUES = sorted(args.eps, reverse=True)
OUT_DIR = (Path(args.out_dir) if Path(args.out_dir).is_absolute()
           else Path(__file__).resolve().parent.parent.parent / "results" / args.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 72)
print(f"  fp_ic_comp: 4D Fokker-Planck initial condition (comp_1 4D form, unit mass)")
print(f"  N={N}, eps sweep={EPS_VALUES}   grid x = 2*pi*k/N")
print(f"  out-dir = {OUT_DIR}")
print("=" * 72, flush=True)

print(f"  building dense T…", flush=True)
t0 = time.perf_counter()
xj = 2 * np.pi * np.arange(N) / N
g0, g1, g2, g3 = np.meshgrid(xj, xj, xj, xj, indexing="ij", sparse=True)
T = (np.exp(-4.0 * (np.cos(g0 - np.pi) + np.cos(g2 - np.pi) - 0.5) ** 2
            + 1.5 * np.sin(g0 - np.pi) * np.sin(g2 - np.pi))
     * np.exp(1.6 * np.cos(g1 - g3) + 1.2 * np.cos(2 * (g1 + g3))))
T = np.ascontiguousarray(T)
T = T / ((2.0 * np.pi) ** 4 * T.mean())            # unit-mass PDF (as fp_gtn.py)
del g0, g1, g2, g3
T_norm = la.norm(T)
H4 = (2.0 * np.pi / N) ** 4
print(f"    elapsed: {time.perf_counter() - t0:.2f}s   shape={T.shape}   "
      f"||T||={T_norm:.4e}   mass={T.sum() * H4:.6f}", flush=True)


def rm_barbell4(n):
    # barbell: physical x0..x3 + internal S4, S5; triangles {0,2,4} and {1,3,5}
    # joined by the edge (4,5); the adjacency used by diffusion_comp and fp_comp
    r = -1
    return np.array([
        [n, 1, r, 1, r, 1],
        [1, n, 1, r, 1, r],
        [r, 1, n, 1, r, 1],
        [1, r, 1, n, 1, r],
        [r, 1, r, 1, 1, r],
        [1, r, 1, r, r, 1],
    ])


def rm_fctn4(n):
    # FCTN: complete graph K4 on the four physical cores
    rm = np.full((4, 4), -1, dtype=int)
    np.fill_diagonal(rm, n)
    return rm


def _ranks_str(cores, rm, d):
    return " ".join(f"({i},{j})={cores[i].shape[j]}"
                    for i in range(d) for j in range(i + 1, d)
                    if rm[i, j] != 1)


def run_topology(label, rm, csv_name, decompose=gtn_svd_ada):
    d = rm.shape[0]
    print(f"\n  ---- {label}  ({d} cores) ----")
    print(f"  {'eps':>10}  {'time':>10}  {'DOF':>10}  {'rel_err':>10}  ranks",
          flush=True)
    csv_path = OUT_DIR / csv_name
    with open(csv_path, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["eps", "time_s", "dof", "rel_err", "ranks"])
        fh.flush()
        for eps in EPS_VALUES:
            t0 = time.perf_counter()
            cores = decompose(T, rm.copy(), eps)
            elapsed = time.perf_counter() - t0
            dof = compute_df(cores)
            err = rel_l2(gtn_to_dense(cores).reshape(T.shape), T)
            rstr = _ranks_str(cores, rm, d)
            print(f"  {eps:>10.0e}  {elapsed:>9.2f}s  {dof:>10,}  "
                  f"{err:>10.2e}  {rstr}", flush=True)
            w.writerow([f"{eps:.0e}", f"{elapsed:.6f}", dof,
                        f"{err:.6e}", rstr])
            fh.flush()
    print(f"  [csv -> {csv_name}]", flush=True)


if args.topo in ("BB", "both"):
    run_topology("GTN-BB  barbell", rm_barbell4(N), "gtn_results.csv")
if args.topo in ("FCTN", "both"):
    run_topology("FCTN  K4", rm_fctn4(N), "fctn_results.csv",
                 decompose=lambda X, rm, eps: fctn_svd(X, eps, verbose=False))

meta = {
    "params": {"N": N, "d": 4,
               "eps_values": [float(e) for e in EPS_VALUES]},
    "function": {
        "name": "fp_initial_condition_comp_1_4d_unit_mass",
        "formula": "T0 = f / ((2pi)^4 mean f),  f = exp(-4(cos(x0-pi)+cos(x2-pi)-0.5)^2 + 1.5 sin(x0-pi)sin(x2-pi)) * exp(1.6 cos(x1-x3) + 1.2 cos(2(x1+x3)))  [comp_1, 4D form]",
        "coupling": "groups {0,2} & {1,3}, separable across groups",
        "norm": float(T_norm), "size": int(T.size),
    },
    "derived": {"dense_dof": int(T.size), "grid_n": N},
    "topology": {"BB": "barbell (6 cores: physical x0..x3, internal S4, S5; edge (4,5))", "FCTN": "K4 fully-connected"},
}
with open(OUT_DIR / "metadata.json", "w") as mf:
    json.dump(meta, mf, indent=2)

print(f"\n  [meta -> metadata.json]   All artefacts in: {OUT_DIR}")
print(f"  Next (TT, HT): matlab -batch "
      f"\"addpath('{Path(__file__).parent}'); "
      f"fp_ic_comp_tt('{args.out_dir}'); fp_ic_comp_ht('{args.out_dir}')\"", flush=True)
