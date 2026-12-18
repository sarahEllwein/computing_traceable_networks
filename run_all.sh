#!/bin/bash
# run_all.sh — reproduce every experiment and figure in this folder, serially.
# (Serial by policy: wall-times per stage are then meaningful.)
# Total runtime ~3.5-4 days, dominated by the fp_comp TT stage (~75 h).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"

echo "=== [1/6] gtn_svd_comp_1 (6D static eps-sweep) ==="
$PY experiments/gtn_svd_comp_1/gtn_svd_comp_1.py --N 24 --out-dir gtn_svd_comp_1
matlab -batch "addpath('experiments/gtn_svd_comp_1'); gtn_svd_comp_1_tt('gtn_svd_comp_1'); gtn_svd_comp_1_ht('gtn_svd_comp_1')"

echo "=== [2/6] gtn_svd_comp_2 (6D static, sigmoid-coupled) ==="
$PY experiments/gtn_svd_comp_2/gtn_svd_comp_2.py --N 24 --out-dir gtn_svd_comp_2
matlab -batch "addpath('experiments/gtn_svd_comp_2'); gtn_svd_comp_2_tt('gtn_svd_comp_2')"
# HT twice: capped at rank N^2 (reference) and uncapped (used in the figure)
matlab -batch "addpath('experiments/gtn_svd_comp_2'); gtn_svd_comp_2_ht('gtn_svd_comp_2','csv_name','ht_results_capped.csv'); gtn_svd_comp_2_ht('gtn_svd_comp_2','max_rank',13824,'csv_name','ht_results.csv')"

echo "=== [3/6] fp_ic_comp (4D static eps-sweep on the Fokker-Planck IC) ==="
$PY experiments/fp_ic_comp/fp_ic_comp.py --N 64 --out-dir fp_ic_comp
matlab -batch "addpath('experiments/fp_ic_comp'); fp_ic_comp_tt('fp_ic_comp'); fp_ic_comp_ht('fp_ic_comp')"

echo "=== [4/6] diffusion_comp (4D heat, dt=2e-4, T=1) ==="
# frame-every 50 puts the marginal frames on a 0.01 time grid
$PY experiments/diffusion_comp/diffusion_gtn.py --dt 2e-4 --n-steps 5000 \
    --frame-every 50 --out-dir diffusion_comp
matlab -batch "addpath('experiments/diffusion_comp'); diffusion_tt('N',64,'nu',1.0,'dt',2e-4,'n_steps',5000,'eps',1e-8,'out_dir','diffusion_comp')"

echo "=== [5/6] fp_comp (4D Fokker-Planck, m=2, eps=1e-9, T=2) — LONG (~82 h) ==="
$PY experiments/fp_comp/fp_gtn.py --N 64 --nu 0.1 --drift-freq 2 \
    --dt 1e-4 --n-steps 20000 --eps 1e-9 --out-dir fp_comp
matlab -batch "addpath('experiments/fp_comp'); fp_tt('N',64,'nu',0.1,'drift_freq',2,'dt',1e-4,'n_steps',20000,'eps',1e-9,'out_dir','fp_comp')"

echo "=== [6/6] all plotters + EPS size fix ==="
matlab -batch "addpath('plotters'); plot_gtn_svd_comp('results/gtn_svd_comp_1'); plot_gtn_svd_comp('results/gtn_svd_comp_2'); plot_fp_ic_comp('results/fp_ic_comp'); plot_spotlight(); plot_diffusion_comp(); plot_diffusion_gtn_err_marg('x0x2'); plot_fp_comp(); plot_fp_gtn_err_marg('x0x2')"
python3 plotters/fix_eps_halfscale.py figures/*.eps
echo "=== RUN_ALL COMPLETE ==="
