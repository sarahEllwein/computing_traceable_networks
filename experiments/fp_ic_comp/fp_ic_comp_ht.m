function fp_ic_comp_ht(out_dir, varargin)
% fp_ic_comp_ht.m  -  HT decomposition of the Fokker-Planck initial condition (htucker).
%
% The Fokker-Planck initial condition on the periodic grid x_j = 2*pi*k/N:
%   f  = exp(-4 (cos(x0-pi)+cos(x2-pi)-0.5)^2 + 1.5 sin(x0-pi) sin(x2-pi))
%        .* exp(1.6 cos(x1-x3) + 1.2 cos(2 (x1+x3)))
%   T0 = f / ((2 pi)^4 mean(f))                       (unit mass)
%   (comp_1 4D form; the fp_comp initial condition)
%
% HT with the default balanced dimension tree (truncate, max rank N^2). Reads <results>/<out_dir>/metadata.json (N, eps_values),
% rebuilds the tensor and, for each eps, records decomposition time, DoF and
% relative L2 error in <results>/<out_dir>/ht_results.csv (eps,time_s,dof,rel_err,ranks).
%
% Usage: matlab -batch "addpath('experiments/fp_ic_comp'); fp_ic_comp_ht('fp_ic_comp')"

p = inputParser;
addParameter(p, 'eps', []);
addParameter(p, 'htucker_path', '~/matlab/htucker_1.2');
parse(p, varargin{:});
addpath(genpath(p.Results.htucker_path));

this = mfilename('fullpath'); [exp_dir, ~, ~] = fileparts(this);
results_dir = fullfile(exp_dir, '..', '..', 'results', out_dir);
meta = jsondecode(fileread(fullfile(results_dir, 'metadata.json')));
N = meta.params.N;
if isempty(p.Results.eps); EPS = meta.params.eps_values(:)'; else; EPS = p.Results.eps; end
fprintf('fp_ic_comp HT: N=%d eps=[%s]\n', N, strtrim(sprintf(' %.0e', EPS)));

xj = 2*pi*(0:N-1)/N;
[g0,g1,g2,g3] = ndgrid(xj,xj,xj,xj);
X = exp(-4*(cos(g0-pi)+cos(g2-pi)-0.5).^2 + 1.5*sin(g0-pi).*sin(g2-pi)) ...
    .* exp(1.6*cos(g1-g3) + 1.2*cos(2*(g1+g3)));
X = X / ((2*pi)^4 * mean(X(:)));     % unit-mass PDF (the fp_comp initial condition)
clear g0 g1 g2 g3; nrm = norm(X(:));

csv_path = fullfile(results_dir, 'ht_results.csv'); fid = fopen(csv_path, 'w');
fprintf(fid, 'eps,time_s,dof,rel_err,ranks\n');
fprintf('  %10s %10s %10s %10s  ranks\n', 'eps','time','dof','rel_err');
opts = struct('max_rank', N*N, 'rel_eps', 0);
for tol = EPS
    opts.rel_eps = tol;
    t0 = tic; ht = truncate(X, opts); el = toc(t0);
    dof = ndofs(ht); Xr = reshape(full(ht), size(X)); err = norm(Xr(:)-X(:))/nrm;
    rstr = strjoin(arrayfun(@(r) sprintf('%d',r), rank(ht), 'UniformOutput', false), '-');
    fprintf('  %10.0e %9.2fs %10d %10.2e  %s\n', tol, el, dof, err, rstr);
    fprintf(fid, '%.0e,%.6f,%d,%.6e,%s\n', tol, el, dof, err, rstr);
end
fclose(fid);
fprintf('  [csv -> %s]\n', csv_path);
end
