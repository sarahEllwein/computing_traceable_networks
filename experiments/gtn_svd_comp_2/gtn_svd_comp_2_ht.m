function gtn_svd_comp_2_ht(out_dir, varargin)
% gtn_svd_comp_2_ht.m  -  HT decomposition of comp_2 (htucker).
%
% comp_2 on the periodic grid x_j = 2*pi*k/N:
%   S1 = -3 (cos(x0-pi)+cos(x2-pi)+cos(x4-pi)-0.5)^2
%        + sin(x0-pi)sin(x2-pi) + sin(x2-pi)sin(x4-pi) + sin(x0-pi)sin(x4-pi)
%   S2 = 1.2 (cos(x1-x3)+cos(x3-x5)+cos(x1-x5)) + 0.8 cos(2(x1+x3+x5))
%   f  = 1 / (1 + exp(-(S1 - S2 + 2)))
%
% HT with the default balanced dimension tree (truncate, max rank N^2). Reads <results>/<out_dir>/metadata.json (N, eps_values),
% rebuilds the tensor and, for each eps, records decomposition time, DoF and
% relative L2 error in <results>/<out_dir>/ht_results.csv (eps,time_s,dof,rel_err,ranks).
%
% Usage: matlab -batch "addpath('experiments/gtn_svd_comp_2'); gtn_svd_comp_2_ht('gtn_svd_comp_2')"

p = inputParser;
addParameter(p, 'eps', []);
addParameter(p, 'max_rank', []);   % default N^2 (capped reference run)
addParameter(p, 'csv_name', 'ht_results.csv');
addParameter(p, 'htucker_path', '~/matlab/htucker_1.2');
parse(p, varargin{:});
addpath(genpath(p.Results.htucker_path));

this = mfilename('fullpath'); [exp_dir, ~, ~] = fileparts(this);
results_dir = fullfile(exp_dir, '..', '..', 'results', out_dir);
meta = jsondecode(fileread(fullfile(results_dir, 'metadata.json')));
N = meta.params.N;
if isempty(p.Results.eps); EPS = meta.params.eps_values(:)'; else; EPS = p.Results.eps; end
fprintf('comp_2 HT: N=%d eps=[%s]\n', N, strtrim(sprintf(' %.0e', EPS)));

xj = 2*pi*(0:N-1)/N;
[g0,g1,g2,g3,g4,g5] = ndgrid(xj,xj,xj,xj,xj,xj);
S1 = -3.0*(cos(g0-pi)+cos(g2-pi)+cos(g4-pi) - 0.5).^2 ...
     + 1.0*(sin(g0-pi).*sin(g2-pi) + sin(g2-pi).*sin(g4-pi) + sin(g0-pi).*sin(g4-pi));
S2 = 1.2*(cos(g1-g3)+cos(g3-g5)+cos(g1-g5)) + 0.8*cos(2*(g1+g3+g5));
X = 1 ./ (1 + exp(-(S1 - S2 + 2.0)));    % comp_2
clear g0 g1 g2 g3 g4 g5 A B; nrm = norm(X(:));

MR = p.Results.max_rank; if isempty(MR); MR = N*N; end
csv_path = fullfile(results_dir, p.Results.csv_name); fid = fopen(csv_path, 'w');
fprintf(fid, 'eps,time_s,dof,rel_err,ranks\n');
fprintf('  %10s %10s %10s %10s  ranks\n', 'eps','time','dof','rel_err');
opts = struct('max_rank', MR, 'rel_eps', 0);
fprintf('  max_rank cap = %d\n', MR);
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
