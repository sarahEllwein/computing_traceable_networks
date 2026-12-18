function diffusion_tt(varargin)
% diffusion_tt.m  -  4D heat equation, TT (TT-Toolbox) vs dense reference.
%
% u_t = nu Lap u on the periodic domain [0,2pi)^4, Fourier collocation, AB2 time
% stepping initialised by one forward-Euler step; the dense solution is integrated
% alongside as the reference. Initial condition comp_1 (see diffusion_gtn.py).
% TT in the default mode order; the Laplacian terms are summed and truncated at tolerance eps every step.
% Records DoF, step time and relative L2 error vs dense every step. Halts if the TT DoF exceeds N^4.
%
% Writes <results>/<out_dir>/tt_results.csv (t,tt_dof,tt_err,tt_step_time_s,dense_step_time_s,ranks)
%        <results>/<marg_out|out_dir>/tt_marg_err.csv, <out_dir>/tt_meta.json
% Also records the (x0,x2)/(x1,x3) marginal errors and a resumable snapshot
% (snapshot_tt.mat; 'resume',true to continue).
%
% Usage: matlab -batch "addpath('experiments/diffusion_comp'); diffusion_tt('N',64,'nu',1.0,'dt',2e-4,'n_steps',5000,'eps',1e-8,'out_dir','diffusion_comp')"

p = inputParser;
addParameter(p, 'N',         64);
addParameter(p, 'nu',        1.0);
addParameter(p, 'dt',        1e-4);
addParameter(p, 'n_steps',   10000);
addParameter(p, 'eps',       1e-8);
addParameter(p, 'out_dir',   '');
addParameter(p, 'tt_toolbox_path', '~/matlab/TT-Toolbox');
addParameter(p, 'log_every', 100);
addParameter(p, 'marginals', true);
addParameter(p, 'marg_out', '');
addParameter(p, 'snap_every', 500);
addParameter(p, 'resume', false);
parse(p, varargin{:});
N = p.Results.N; nu = p.Results.nu; DT = p.Results.dt;
N_STEPS = p.Results.n_steps; EPS = p.Results.eps; out_dir = p.Results.out_dir;
log_every = p.Results.log_every;
do_marg = p.Results.marginals; marg_out = p.Results.marg_out;
if isempty(marg_out); marg_out = out_dir; end
snap_every = p.Results.snap_every; do_resume = p.Results.resume;
addpath(genpath(p.Results.tt_toolbox_path));

this = mfilename('fullpath'); [exp_dir, ~, ~] = fileparts(this);
results_dir = fullfile(exp_dir, '..', '..', 'results', out_dir);
if ~exist(results_dir, 'dir'); mkdir(results_dir); end
snap_path = fullfile(results_dir, 'snapshot_tt.mat');
snap_prev = fullfile(results_dir, 'snapshot_tt_prev.mat');
tt_marg = zeros(N_STEPS, 3);   % [t, err(x0,x2), err(x1,x3)] per step (if do_marg)

% grid + Fourier D2
xj = 2*pi*(0:N-1)/N;
[ii, jj] = ndgrid(0:N-1, 0:N-1); sgn = (-1).^(ii + jj);
[Xi, Xj] = ndgrid(xj, xj); diffm = Xi - Xj; safe = diffm; safe(ii == jj) = 1;
D = sgn ./ (2 * tan(safe / 2)); D(ii == jj) = 0; D2 = D * D;

% IC
[g0, g1, g2, g3] = ndgrid(xj, xj, xj, xj);
T0 = exp(-4*(cos(g0-pi)+cos(g2-pi)-0.5).^2 + 1.5*sin(g0-pi).*sin(g2-pi)) ...
                       .* exp(1.6*cos(g1-g3) + 1.2*cos(2*(g1+g3)));   % comp_1

clear g0 g1 g2 g3 A B;
DENSE = numel(T0);

dense_t = zeros(N_STEPS,1); tt_t = zeros(N_STEPS,1);
tt_err = zeros(N_STEPS,1); tt_dof = zeros(N_STEPS,1); tt_rk = cell(N_STEPS,1);
step0 = 0; halted = false;

if do_resume && exist(snap_path, 'file') == 2
    S = load(snap_path);
    u_tt = S.u_tt; u_dense = S.u_dense; Fd_prev = S.Fd_prev; Ftt_prev = S.Ftt_prev;
    step0 = S.step;
    n0 = min(step0, N_STEPS);
    dense_t(1:n0) = S.dense_t(1:n0); tt_t(1:n0) = S.tt_t(1:n0);
    tt_err(1:n0) = S.tt_err(1:n0); tt_dof(1:n0) = S.tt_dof(1:n0);
    tt_rk(1:n0) = S.tt_rk(1:n0); tt_marg(1:n0,:) = S.tt_marg(1:n0,:);
    fprintf('[RESUME] from step %d (t=%.4f), TT DOF %d\n', step0, step0*DT, mem(u_tt));
else
    u_tt = tt_tensor(T0, EPS);
    u_dense = T0; Fd_prev = []; Ftt_prev = [];
    init_full = reshape(full(u_tt), size(T0));
    fprintf('4D diffusion TT N=%d nu=%g dt=%.1e steps=%d eps=%.1e dense=%d\n', ...
            N, nu, DT, N_STEPS, EPS, DENSE);
    fprintf('  init: rank %s DOF %d recon %.2e\n', rank_str(u_tt), mem(u_tt), ...
            norm(init_full(:) - T0(:)) / norm(T0(:)));
    clear init_full;
end
N_DONE = N_STEPS;

    function write_out(n_done, outcome)
        csv_path = fullfile(results_dir, 'tt_results.csv'); fid = fopen(csv_path, 'w');
        fprintf(fid, 't,tt_dof,tt_err,tt_step_time_s,dense_step_time_s,ranks\n');
        for k = 1:n_done
            rstr = strjoin(arrayfun(@(rr) sprintf('%d',rr), tt_rk{k}, 'UniformOutput', false), '-');
            fprintf(fid, '%.6e,%d,%.6e,%.6f,%.6f,%s\n', k*DT, tt_dof(k), tt_err(k), tt_t(k), dense_t(k), rstr);
        end
        fclose(fid);
        if do_marg
            md = fullfile(exp_dir, '..', '..', 'results', marg_out);
            if ~exist(md, 'dir'); mkdir(md); end
            mf = fopen(fullfile(md, 'tt_marg_err.csv'), 'w');
            fprintf(mf, 't,tt_err_x0x2,tt_err_x1x3\n');
            for k = 1:n_done; fprintf(mf, '%.6e,%.6e,%.6e\n', tt_marg(k,1), tt_marg(k,2), tt_marg(k,3)); end
            fclose(mf);
        end
        meta = struct();
        meta.experiment = out_dir; meta.script = 'diffusion_tt.m';
        meta.method = 'TT (natural mode order, TT-Toolbox), AB2, round(.,eps) per term-sum and per step';
        meta.run_utc = string(datetime('now','TimeZone','UTC','Format','yyyy-MM-dd''T''HH:mm:ss'));
        meta.outcome = outcome;
        meta.params = struct('N',N,'nu',nu,'dt',DT,'n_steps',N_STEPS,'eps',EPS, ...
                             'log_every',log_every,'marginals',do_marg,'marg_out',marg_out, ...
                             'snap_every',snap_every,'integrator','AB2 (FE first step)');
        meta.physics = struct('pde','u_t = nu*Laplacian(u), periodic [0,2pi)^4', ...
                              'diffusion_coeff_nu',nu,'advection_coeff',0.0, ...
                              'drift_frequency_m','none','drift_term','none (pure diffusion)');
        meta.derived = struct('dense_dof',DENSE,'grid_n',N);
        meta.steps_completed = n_done; meta.halted = halted;
        if n_done > 0
            meta.final_dof = tt_dof(n_done); meta.final_err = tt_err(n_done);
        end
        mfid = fopen(fullfile(results_dir, 'tt_meta.json'), 'w');
        fprintf(mfid, '%s', jsonencode(meta, 'PrettyPrint', true)); fclose(mfid);
    end

    function save_snap(step)
        tmp = fullfile(results_dir, 'snapshot_tt_new.mat');
        save(tmp, 'u_tt', 'u_dense', 'Fd_prev', 'Ftt_prev', 'step', ...
             'dense_t', 'tt_t', 'tt_err', 'tt_dof', 'tt_rk', 'tt_marg', '-v7.3');
        if exist(snap_path, 'file') == 2; movefile(snap_path, snap_prev); end
        movefile(tmp, snap_path);
    end

fprintf('  %5s %10s %10s %10s %8s\n', 'step','t','tt_err','tt_dof','tt_s');
for step = step0+1:N_STEPS
    t0 = tic;
    Fd = nu * lap4(u_dense, D2);
    if step == 1; u_dense = u_dense + DT*Fd; else; u_dense = u_dense + DT*(1.5*Fd - 0.5*Fd_prev); end
    Fd_prev = Fd; dense_t(step) = toc(t0);

    t0 = tic;
    Ftt = apply_D2_mode(u_tt, D2, 1);
    for k = 2:4; Ftt = Ftt + apply_D2_mode(u_tt, D2, k); Ftt = round(Ftt, EPS); end
    Ftt = nu * Ftt; Ftt = round(Ftt, EPS);
    if step == 1; u_tt = u_tt + DT*Ftt; else; u_tt = u_tt + DT*1.5*Ftt + (-DT*0.5)*Ftt_prev; end
    u_tt = round(u_tt, EPS); Ftt_prev = Ftt; tt_t(step) = toc(t0);

    uf = reshape(full(u_tt), size(u_dense));
    tt_err(step) = norm(uf(:) - u_dense(:)) / norm(u_dense(:));
    tt_dof(step) = mem(u_tt); tt_rk{step} = u_tt.r;
    if do_marg                                   % pairwise marginal error vs dense
        m02d = squeeze(sum(sum(u_dense,4),2)); m13d = squeeze(sum(sum(u_dense,3),1));
        m02t = squeeze(sum(sum(uf,4),2));        m13t = squeeze(sum(sum(uf,3),1));
        tt_marg(step,:) = [step*DT, norm(m02t(:)-m02d(:))/norm(m02d(:)), ...
                                    norm(m13t(:)-m13d(:))/norm(m13d(:))];
    end
    if mod(step,log_every)==0 || step==1 || step==N_STEPS
        fprintf('  %5d %10.2e %10.3e %10d %8.3f\n', step, step*DT, tt_err(step), tt_dof(step), tt_t(step));
        write_out(step, sprintf('running (through step %d)', step));
    end
    if mod(step, snap_every) == 0; save_snap(step); end
    if tt_dof(step) > DENSE
        fprintf('  [STOP] TT DOF %d > dense %d at step %d -- halting.\n', tt_dof(step), DENSE, step);
        N_DONE = step; halted = true; break;
    end
    N_DONE = step;
end

write_out(N_DONE, ternary(halted, 'halted', 'completed'));
save_snap(N_DONE);
fprintf('  [csv + tt_meta.json -> %s]  halted=%d\n', results_dir, halted);
end

% =======================================================================
function out = ternary(c, a, b)
    if c; out = a; else; out = b; end
end

function s = rank_str(tt)
    s = strjoin(arrayfun(@(r) sprintf('%d',r), tt.r, 'UniformOutput', false), '-');
end

function tt_out = apply_D2_mode(tt_in, D2, k)
    cores = core2cell(tt_in); c = cores{k}; sz = size(c, 1:3);
    cm = reshape(permute(c, [2 1 3]), sz(2), sz(1)*sz(3)); cm = D2 * cm;
    cores{k} = permute(reshape(cm, sz(2), sz(1), sz(3)), [2 1 3]);
    tt_out = cell2core(tt_tensor, cores);
end

function Lu = lap4(u, D2)
    Lu = mode_k(u,D2,1) + mode_k(u,D2,2) + mode_k(u,D2,3) + mode_k(u,D2,4);
end

function out = mode_k(u, M, k)
    sz = size(u); perm = [k, setdiff(1:4, k)]; up = permute(u, perm);
    upm = M * reshape(up, sz(k), []); out_p = reshape(upm, [sz(k), sz(perm(2:end))]);
    invp = zeros(1,4); invp(perm) = 1:4; out = permute(out_p, invp);
end
