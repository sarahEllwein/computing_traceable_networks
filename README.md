# Computing Traceable Networks

Code and data for the GTN (graph tensor network) experiments: static decompositions
(`gtn_svd_comp_1`, `gtn_svd_comp_2`, `fp_ic_comp`) and dynamic runs
(`diffusion_comp`, `fp_comp`). The static decompositions are compared against TT and HT,
the dynamic runs against TT.

```
gtn.py          GTN-SVD, addition, rounding, contraction (all GTN methods)
experiments/    one folder per experiment: a Python script (GTN) and MATLAB scripts (TT; HT for the static decompositions)
plotters/       MATLAB figure scripts, one per figure
results/        CSV output and metadata of every run
figures/        .eps and .png of every figure
run_all.sh      reproduces every result and figure, serially
```

## Requirements

Python 3.10+ with `numpy` and `scipy`:

```bash
pip install numpy scipy
```

MATLAB (R2024b used) with
[TT-Toolbox](https://github.com/oseledets/TT-Toolbox) at `~/matlab/TT-Toolbox` and
[htucker 1.2](https://www.epfl.ch/labs/anchp/index-html/software/htucker/) at
`~/matlab/htucker_1.2` (other locations: pass `'tt_toolbox_path'` / `'htucker_path'`
to the MATLAB scripts).

## Running

Everything, in order (several days; the Fokker-Planck namely):

```bash
./run_all.sh
```

A single experiment, e.g. the 6D functions:

```bash
python -u experiments/gtn_svd_comp_1/gtn_svd_comp_1.py --N 24 --out-dir gtn_svd_comp_1
matlab -batch "addpath('experiments/gtn_svd_comp_1'); gtn_svd_comp_1_tt('gtn_svd_comp_1'); gtn_svd_comp_1_ht('gtn_svd_comp_1')"
matlab -batch "addpath('plotters'); plot_gtn_svd_comp('results/gtn_svd_comp_1')"
python3 plotters/fix_eps_halfscale.py figures/gtn_svd_comp_1.eps
```

Each script's header documents its arguments. The last line corrects a macOS
MATLAB EPS export bug (vector output at half size); it only touches `.eps` files.
