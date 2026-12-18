"""
gtn_svd_comp_2.py — 6D static decomposition, comp_2
====================================================

Decomposes comp_2 on the periodic grid x_j = 2*pi*k/N for a sweep of
tolerances eps and records, per eps, the decomposition time, the storage
DoF and the relative L2 reconstruction error. GTN-BB and GTN-BT are
decomposed with gtn_svd_ada, FCTN with fctn_svd.

    S1 = -3 (cos(x0-pi) + cos(x2-pi) + cos(x4-pi) - 0.5)^2
         + sin(x0-pi) sin(x2-pi) + sin(x2-pi) sin(x4-pi) + sin(x0-pi) sin(x4-pi)
    S2 = 1.2 (cos(x1-x3) + cos(x3-x5) + cos(x1-x5)) + 0.8 cos(2 (x1+x3+x5))
    f  = 1 / (1 + exp(-(S1 - S2 + 2)))

Topologies (rank adjacency matrices):
    GTN-BB  rm_barbell : 8 cores; cycles x0-x2-x4-S6 and x1-x3-x5-S7
                         (S6, S7 internal), joined by the edge (S6,S7)
    GTN-BT  rm_bt      : 6 cores; triangles {x0,x2,x4} and {x1,x3,x5},
                         joined by the edge (x4,x5)
    FCTN    rm_fctn    : complete graph K6 on the six physical cores (fctn_svd)

Outputs (results/<out-dir>/):
    gtn_results.csv      GTN-BB      (eps,time_s,dof,rel_err,ranks)
    gtn_bt_results.csv   GTN-BT
    fctn_results.csv     FCTN
    metadata.json        parameters and function definition

Companions: gtn_svd_comp_2_tt.m (TT), gtn_svd_comp_2_ht.m (HT),
            ../../plotters/plot_gtn_svd_comp.m

time_s covers the decomposition only.

CLI:
    python -u gtn_svd_comp_2.py [--N 24] [--eps 1e-4 1e-6 1e-8 1e-10]
        [--out-dir gtn_svd_comp_2] [--topo BB|BT|FCTN|all]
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from gtn import gtn_svd_ada, fctn_svd, gtn_to_dense, compute_df, rel_l2

parser = argparse.ArgumentParser(description="6D exp-of-sum block-mix (comparison #3).")
parser.add_argument("--N", type=int, default=24)
parser.add_argument("--eps", type=float, nargs="+",
                    default=[1e-4, 1e-6, 1e-8, 1e-10])
parser.add_argument("--out-dir", type=str,
                    default="gtn_svd_comp_2")
parser.add_argument("--topo", choices=["BB", "BT", "FCTN", "all"], default="all",
                    help="which topology to run: barbell (BB), bowtie (BT), "
                         "fully-connected (FCTN), or all")
args = parser.parse_args()

N = args.N
EPS_VALUES = sorted(args.eps, reverse=True)
OUT_DIR = (Path(args.out_dir) if Path(args.out_dir).is_absolute()
           else Path(__file__).resolve().parent.parent.parent / "results" / args.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 72)
print(f"  comp_2: 6D, f = 1 / (1 + exp(-(S1 - S2 + 2)))")
print(f"  N={N}, eps sweep={EPS_VALUES}   grid x = 2*pi*k/N")
print(f"  out-dir = {OUT_DIR}")
print("=" * 72, flush=True)

print(f"  building dense T…", flush=True)
t0 = time.perf_counter()
xj = 2 * np.pi * np.arange(N) / N
g0, g1, g2, g3, g4, g5 = np.meshgrid(xj, xj, xj, xj, xj, xj,
                                     indexing="ij", sparse=True)

A = (np.cos(g0 - np.pi) + np.cos(g2 - np.pi) + np.cos(g4 - np.pi))
S1 = (-3.0 * (A - 0.5) ** 2
      + 1.0 * (np.sin(g0 - np.pi) * np.sin(g2 - np.pi)
               + np.sin(g2 - np.pi) * np.sin(g4 - np.pi)
               + np.sin(g0 - np.pi) * np.sin(g4 - np.pi)))
S2 = (1.2 * (np.cos(g1 - g3) + np.cos(g3 - g5) + np.cos(g1 - g5))
      + 0.8 * np.cos(2 * (g1 + g3 + g5)))
T = 1.0 / (1.0 + np.exp(-(S1 - S2 + 2.0)))
del g0, g1, g2, g3, g4, g5, A, S1, S2
T_norm = la.norm(T)
print(f"    elapsed: {time.perf_counter() - t0:.2f}s   shape={T.shape}   "
      f"||T||={T_norm:.4e}", flush=True)


def rm_barbell(n):
    # barbell: two 4-cycles 0-2-4-6 and 1-3-5-7 (physical {0,2,4} + internal 6;
    # physical {1,3,5} + internal 7) joined by the edge (6,7)
    r = -1
    return np.array([
        [n, 1, r, 1, 1, 1, r, 1],
        [1, n, 1, r, 1, 1, 1, r],
        [r, 1, n, 1, r, 1, 1, 1],
        [1, r, 1, n, 1, r, 1, 1],
        [1, 1, r, 1, n, 1, r, 1],
        [1, 1, 1, r, 1, n, 1, r],
        [r, 1, 1, 1, r, 1, 1, r],
        [1, r, 1, 1, 1, r, r, 1],
    ])


def rm_bt(n):
    # bowtie: two triangles {0,2,4} and {1,3,5} joined by the edge (4,5);
    # 6 cores, all physical
    r = -1
    return np.array([
        [n, 1, r, 1, r, 1],
        [1, n, 1, r, 1, r],
        [r, 1, n, 1, r, 1],
        [1, r, 1, n, 1, r],
        [r, 1, r, 1, n, r],
        [1, r, 1, r, r, n],
    ])


def rm_fctn(n):
    # FCTN: complete graph K6 on the six physical cores
    rm = np.full((6, 6), -1, dtype=int)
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


if args.topo in ("BB", "all"):
    run_topology("GTN-BB  barbell", rm_barbell(N), "gtn_results.csv")
if args.topo in ("BT", "all"):
    run_topology("GTN-BT  bowtie", rm_bt(N), "gtn_bt_results.csv")
if args.topo in ("FCTN", "all"):
    run_topology("FCTN  K6", rm_fctn(N), "fctn_results.csv",
                 decompose=lambda X, rm, eps: fctn_svd(X, eps, verbose=False))

meta = {
    "params": {"N": N, "d": 6,
               "eps_values": [float(e) for e in EPS_VALUES]},
    "function": {
        "name": "comp_2",
        "formula": "sigmoid(S1 - S2 + 2), S1=-3(cos(x0-pi)+cos(x2-pi)+cos(x4-pi)-0.5)^2 + 1.0(sin(x0-pi)sin(x2-pi)+sin(x2-pi)sin(x4-pi)+sin(x0-pi)sin(x4-pi)), S2=1.2(cos(x1-x3)+cos(x3-x5)+cos(x1-x5)) + 0.8 cos(2(x1+x3+x5)); the sigmoid couples the two triples (non-separable)",
        "coupling": "groups {0,2,4} & {1,3,5}, coupled by the sigmoid (non-separable)",
        "norm": float(T_norm), "size": int(T.size),
    },
    "topology": {"BB": "barbell", "BT": "bowtie", "FCTN": "K6 fully-connected"},
}
with open(OUT_DIR / "metadata.json", "w") as mf:
    json.dump(meta, mf, indent=2)

print(f"\n  [meta -> metadata.json]   All artefacts in: {OUT_DIR}")
print(f"  Next (TT, HT): matlab -batch "
      f"\"addpath('{Path(__file__).parent}'); "
      f"gtn_svd_comp_2_tt('{args.out_dir}'); gtn_svd_comp_2_ht('{args.out_dir}')\"", flush=True)
