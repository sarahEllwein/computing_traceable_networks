function fp_tt(varargin)
% fp_tt.m  -  4D Fokker-Planck equation, TT (TT-Toolbox) vs dense reference.
%
% p_t = -div(mu p) + nu Lap p on the periodic domain [0,2pi)^4, Fourier collocation,
% AB2 time stepping initialised by one forward-Euler step; the dense solution is
% integrated alongside as the reference. Divergence-free double-vortex drift with
% frequency m = drift_freq:
%   mu0 =  sin(m x0) cos(m x2),  mu2 = -cos(m x0) sin(m x2)
%   mu1 =  sin(m x1) cos(m x3),  mu3 = -cos(m x1) sin(m x3)
% so -div(mu p) = -mu . grad p (a first derivative on one mode and a diagonal
% scaling on its partner). Initial condition comp_1 normalised to unit mass
% (see fp_gtn.py).
% TT in the default mode order; the 8 right-hand-side terms are summed and truncated at tolerance eps every step.
% Records DoF, step time, relative L2 error vs dense and total mass every step. Halts if the TT DoF exceeds N^4.
%
% Writes <results>/<out_dir>/tt_results.csv (t,tt_dof,tt_err,tt_mass,tt_step_time_s,dense_step_time_s,ranks)
%        <results>/<marg_out|out_dir>/tt_marg_err.csv, <out_dir>/tt_meta.json
% Also records the (x0,x2)/(x1,x3) marginal errors and a resumable snapshot
% (snapshot_tt.mat; 'resume',true to continue).
%
% Usage: matlab -batch "addpath('experiments/fp_comp'); fp_tt('N',64,'nu',0.1,'drift_freq',2,'dt',1e-4,'n_steps',20000,'eps',1e-9,'out_dir','fp_comp')"

p = inputParser;
addParameter(p, 'N',         64);
addParameter(p, 'nu',        0.1);
addParameter(p, 'dt',        1e-4);
addParameter(p, 'n_steps',   10000);
addParameter(p, 'eps',       1e-8);
addParameter(p, 'out_dir',   '');
addParameter(p, 'tt_toolbox_path', '~/matlab/TT-Toolbox');
addParameter(p, 'log_every', 100);
addParameter(p, 'marginals', true);      % record the (x0,x2)/(x1,x3) marginals
addParameter(p, 'marg_out', '');         % dir for tt_marg_err.csv
addParameter(p, 'drift_freq', 1.0);      % spatial frequency multiplier m in drift
addParameter(p, 'snap_every', 500);
addParameter(p, 'resume', false);
% optional diagnostics (default off)
addParameter(p, 'dense_ref_read', '');   % dir of ud_<step>.mat: skip the dense integration
addParameter(p, 'round_log', false);     % every 100 steps: ||Y - round(Y)||_F/||Y||_F of the step's final round
addParameter(p, 'cache_every', 100);
parse(p, varargin{:});
ic = 'comp1'; N = p.Results.N; nu = p.Results.nu; DT = p.Results.dt;
N_STEPS = p.Results.n_steps; EPS = p.Results.eps; out_dir = p.Results.out_dir;
log_every = p.Results.log_every;
do_marg = p.Results.marginals; marg_out = p.Results.marg_out; MF = p.Results.drift_freq;
if isempty(marg_out); marg_out = out_dir; end
snap_every = p.Results.snap_every; do_resume = p.Results.resume;
dense_ref_read = p.Results.dense_ref_read; do_round_log = p.Results.round_log;
cache_every = p.Results.cache_every;
tt_round = zeros(N_STEPS, 4);   % [step, t, round_rel_err, ratio_err_over_eps] (if do_round_log)
addpath(genpath(p.Results.tt_toolbox_path));

this = mfilename('fullpath'); [exp_dir, ~, ~] = fileparts(this);
results_dir = fullfile(exp_dir, '..', '..', 'results', out_dir);
if ~exist(results_dir, 'dir'); mkdir(results_dir); end
snap_path = fullfile(results_dir, 'snapshot_tt.mat');
snap_prev = fullfile(results_dir, 'snapshot_tt_prev.mat');
tt_marg = zeros(N_STEPS, 3);   % [t, err(x0,x2), err(x1,x3)] per step (if do_marg)

% grid + Fourier 1st/2nd-deriv
xj = 2*pi*(0:N-1)/N; H4 = (2*pi/N)^4;
[ii, jj] = ndgrid(0:N-1, 0:N-1); sgn = (-1).^(ii + jj);
[Xi, Xj] = ndgrid(xj, xj); diffm = Xi - Xj; safe = diffm; safe(ii == jj) = 1;
D = sgn ./ (2 * tan(safe / 2)); D(ii == jj) = 0; D2 = D * D;
SINm = diag(sin(MF*xj)); COSm = diag(cos(MF*xj));

% initial condition comp_1 (natural order x0,x1,x2,x3) + drift fields
[g0, g1, g2, g3] = ndgrid(xj, xj, xj, xj);
T0 = exp(-4*(cos(g0-pi)+cos(g2-pi)-0.5).^2 + 1.5*sin(g0-pi).*sin(g2-pi)) ...
     .* exp(1.6*cos(g1-g3) + 1.2*cos(2*(g1+g3)));                 % comp_1
T0 = T0 / ((2*pi)^4 * mean(T0(:)));      % normalize to unit mass (valid PDF)
MU0 =  sin(MF*g0).*cos(MF*g2); MU1 =  sin(MF*g1).*cos(MF*g3);
MU2 = -cos(MF*g0).*sin(MF*g2); MU3 = -cos(MF*g1).*sin(MF*g3);
clear g0 g1 g2 g3;
DENSE = numel(T0);

dense_t = zeros(N_STEPS,1); tt_t = zeros(N_STEPS,1);
tt_err = zeros(N_STEPS,1); tt_dof = zeros(N_STEPS,1); tt_mass = zeros(N_STEPS,1);
tt_rk = cell(N_STEPS,1);
step0 = 0; N_DONE = N_STEPS; halted = false;
if do_resume && exist(snap_path, 'file') == 2
    S = load(snap_path);
    u_tt = S.u_tt; u_dense = S.u_dense; Fd_prev = S.Fd_prev; Ftt_prev = S.Ftt_prev;
    step0 = S.step; n0 = min(step0, N_STEPS);
    dense_t(1:n0) = S.dense_t(1:n0); tt_t(1:n0) = S.tt_t(1:n0);
    tt_err(1:n0) = S.tt_err(1:n0); tt_dof(1:n0) = S.tt_dof(1:n0);
    tt_mass(1:n0) = S.tt_mass(1:n0); tt_rk(1:n0) = S.tt_rk(1:n0);
    tt_marg(1:n0,:) = S.tt_marg(1:n0,:);
    fprintf('[RESUME] from step %d (t=%.4f), TT DOF %d\n', step0, step0*DT, mem(u_tt));
else
    u_tt = tt_tensor(T0, EPS);
    u_dense = T0; Fd_prev = []; Ftt_prev = [];
    init_full = reshape(full(u_tt), size(T0));
    fprintf('4D Fokker-Planck TT ic=%s N=%d nu=%g dt=%.1e steps=%d eps=%.1e dense=%d\n', ...
            ic, N, nu, DT, N_STEPS, EPS, DENSE);
    fprintf('  init: rank %s DOF %d recon %.2e mass %.6f\n', rank_str(u_tt), mem(u_tt), ...
            norm(init_full(:) - T0(:)) / norm(T0(:)), sum(init_full(:))*H4);
    clear init_full;
end

fprintf('  %5s %10s %10s %10s %8s %8s\n', 'step','t','tt_err','tt_dof','mass','tt_s');
for step = step0+1:N_STEPS
    t0 = tic;
    if isempty(dense_ref_read)
        Fd = fp_rhs(u_dense, D, D2, nu, MU0, MU1, MU2, MU3);
        if step == 1; u_dense = u_dense + DT*Fd; else; u_dense = u_dense + DT*(1.5*Fd - 0.5*Fd_prev); end
        Fd_prev = Fd; have_ref = true;
    else
        have_ref = (mod(step, cache_every) == 0 || step == N_STEPS);
        if have_ref; Sref = load(fullfile(dense_ref_read, sprintf('ud_%06d.mat', step))); u_dense = Sref.ud; end
    end
    dense_t(step) = toc(t0);

    t0 = tic;
    % diffusion: nu * Lap p
    Ftt = apply_mat_mode(u_tt, D2, 1);
    for k = 2:4; Ftt = Ftt + apply_mat_mode(u_tt, D2, k); Ftt = round(Ftt, EPS); end
    Ftt = nu * Ftt; Ftt = round(Ftt, EPS);
    % drift: -mu.grad p  (4 terms, signs folded into the self matrix)
    Ftt = Ftt + drift_term(u_tt, (-SINm)*D, 1, COSm, 3); Ftt = round(Ftt, EPS);  % D_0
    Ftt = Ftt + drift_term(u_tt, ( SINm)*D, 3, COSm, 1); Ftt = round(Ftt, EPS);  % D_2
    Ftt = Ftt + drift_term(u_tt, (-SINm)*D, 2, COSm, 4); Ftt = round(Ftt, EPS);  % D_1
    Ftt = Ftt + drift_term(u_tt, ( SINm)*D, 4, COSm, 2); Ftt = round(Ftt, EPS);  % D_3
    if step == 1; u_tt = u_tt + DT*Ftt; else; u_tt = u_tt + DT*1.5*Ftt + (-DT*0.5)*Ftt_prev; end
    log_round = do_round_log && (mod(step, cache_every) == 0 || step == N_STEPS);
    if log_round; Yf = full(u_tt); end           % Y = the unrounded updated state
    u_tt = round(u_tt, EPS); Ftt_prev = Ftt; tt_t(step) = toc(t0);
    if log_round
        Rf = full(u_tt); rerr = norm(Rf(:) - Yf(:)) / norm(Yf(:));
        tt_round(step, :) = [step, step*DT, rerr, rerr / EPS]; clear Yf Rf;
    end

    uf = reshape(full(u_tt), size(u_dense));
    if have_ref; tt_err(step) = norm(uf(:) - u_dense(:)) / norm(u_dense(:)); else; tt_err(step) = NaN; end
    tt_dof(step) = mem(u_tt); tt_mass(step) = sum(uf(:))*H4; tt_rk{step} = u_tt.r;
    if do_marg && have_ref                       % pairwise marginal error vs dense
        m02d = squeeze(sum(sum(u_dense,4),2)); m13d = squeeze(sum(sum(u_dense,3),1));
        m02t = squeeze(sum(sum(uf,4),2));        m13t = squeeze(sum(sum(uf,3),1));
        tt_marg(step,:) = [step*DT, norm(m02t(:)-m02d(:))/norm(m02d(:)), ...
                                    norm(m13t(:)-m13d(:))/norm(m13d(:))];
    end
    if mod(step,log_every)==0 || step==1 || step==N_STEPS
        fprintf('  %5d %10.2e %10.3e %10d %8.5f %8.3f\n', step, step*DT, tt_err(step), tt_dof(step), tt_mass(step), tt_t(step));
        write_out(step, false);
    end
    if mod(step, snap_every) == 0; save_snap(step); end
    if tt_dof(step) > DENSE
        fprintf('  [STOP] TT DOF %d > dense %d at step %d -- halting.\n', tt_dof(step), DENSE, step);
        N_DONE = step; halted = true; break;
    end
    N_DONE = step;
end

write_out(N_DONE, true);
save_snap(N_DONE);
fprintf('  [csv + tt_meta -> %s]  halted=%d\n', results_dir, halted);

    function write_out(n_done, final)
        csv_path = fullfile(results_dir, 'tt_results.csv'); fid = fopen(csv_path, 'w');
        fprintf(fid, 't,tt_dof,tt_err,tt_mass,tt_step_time_s,dense_step_time_s,ranks\n');
        for k = 1:n_done
            rstr = strjoin(arrayfun(@(rr) sprintf('%d',rr), tt_rk{k}, 'UniformOutput', false), '-');
            fprintf(fid, '%.6e,%d,%.6e,%.16e,%.6f,%.6f,%s\n', k*DT, tt_dof(k), tt_err(k), tt_mass(k), tt_t(k), dense_t(k), rstr);
        end
        fclose(fid);
        if do_round_log
            rf = fopen(fullfile(results_dir, 'tt_round_log.csv'), 'w');
            fprintf(rf, 'step,t,round_rel_err,eps,ratio_err_over_eps\n');
            for k = 1:n_done
                if tt_round(k,1) > 0; fprintf(rf, '%d,%.6e,%.6e,%.1e,%.6e\n', tt_round(k,1), tt_round(k,2), tt_round(k,3), EPS, tt_round(k,4)); end
            end
            fclose(rf);
        end
        write_meta(results_dir, exp_dir, ic, N, nu, DT, N_STEPS, EPS, MF, out_dir, DENSE, ...
                   halted, n_done, tt_dof(max(n_done,1)), tt_err(max(n_done,1)), tt_rk{max(n_done,1)});
        if do_marg
            md = fullfile(exp_dir, '..', '..', 'results', marg_out);
            if ~exist(md, 'dir'); mkdir(md); end
            mf = fopen(fullfile(md, 'tt_marg_err.csv'), 'w');
            fprintf(mf, 't,tt_err_x0x2,tt_err_x1x3\n');
            for k = 1:n_done; fprintf(mf, '%.6e,%.6e,%.6e\n', tt_marg(k,1), tt_marg(k,2), tt_marg(k,3)); end
            fclose(mf);
            if final; fprintf('  [tt marginals -> %s/tt_marg_err.csv]\n', md); end
        end
    end

    function save_snap(step)
        tmp = fullfile(results_dir, 'snapshot_tt_new.mat');
        save(tmp, 'u_tt', 'u_dense', 'Fd_prev', 'Ftt_prev', 'step', ...
             'dense_t', 'tt_t', 'tt_err', 'tt_dof', 'tt_mass', 'tt_rk', 'tt_marg', '-v7.3');
        if exist(snap_path, 'file') == 2; movefile(snap_path, snap_prev); end
        movefile(tmp, snap_path);
    end
end

% =======================================================================
function F = fp_rhs(u, D, D2, nu, MU0, MU1, MU2, MU3)
    F = nu * (mode_k(u,D2,1) + mode_k(u,D2,2) + mode_k(u,D2,3) + mode_k(u,D2,4));
    drift = MU0.*mode_k(u,D,1) + MU1.*mode_k(u,D,2) + MU2.*mode_k(u,D,3) + MU3.*mode_k(u,D,4);
    F = F - drift;
end
function s = rank_str(tt)
    s = strjoin(arrayfun(@(r) sprintf('%d',r), tt.r, 'UniformOutput', false), '-');
end
function tt_out = apply_mat_mode(tt_in, M, k)
    cores = core2cell(tt_in); c = cores{k}; sz = size(c, 1:3);
    cm = reshape(permute(c, [2 1 3]), sz(2), sz(1)*sz(3)); cm = M * cm;
    cores{k} = permute(reshape(cm, sz(2), sz(1), sz(3)), [2 1 3]);
    tt_out = cell2core(tt_tensor, cores);
end
function tt_out = drift_term(tt_in, Mself, kself, Mpart, kpart)
    t = apply_mat_mode(tt_in, Mself, kself);
    tt_out = apply_mat_mode(t, Mpart, kpart);
end
function out = mode_k(u, M, k)
    sz = size(u); perm = [k, setdiff(1:4, k)]; up = permute(u, perm);
    upm = M * reshape(up, sz(k), []); out_p = reshape(upm, [sz(k), sz(perm(2:end))]);
    invp = zeros(1,4); invp(perm) = 1:4; out = permute(out_p, invp);
end
function write_meta(results_dir, exp_dir, ic, N, nu, DT, N_STEPS, EPS, MF, out_dir, DENSE, ...
                    halted, N_DONE, final_dof, final_err, final_r)
    [st, gc] = system(sprintf('git -C "%s" rev-parse --short HEAD', exp_dir));
    if st ~= 0; commit = ''; else; commit = strtrim(gc); end
    drift = sprintf(['double-vortex (div-free), planes (x0,x2)&(x1,x3): ', ...
        'mu0=sin(%g x0)cos(%g x2), mu2=-cos(%g x0)sin(%g x2), ', ...
        'mu1=sin(%g x1)cos(%g x3), mu3=-cos(%g x1)sin(%g x3)'], MF,MF,MF,MF,MF,MF,MF,MF);
    rstr = strjoin(arrayfun(@(rr) sprintf('%d',rr), final_r(:)', 'UniformOutput', false), '-');
    meta = struct();
    meta.experiment = out_dir;
    meta.script     = 'fp_tt.m';
    meta.method     = 'TT (TT-Toolbox, natural mode order)';
    meta.run_utc    = char(datetime('now','TimeZone','UTC','Format','yyyy-MM-dd''T''HH:mm:ssXXX'));
    meta.git_commit = commit;
    meta.params  = struct('ic','comp1','N',N,'nu',nu,'dt',DT,'n_steps',N_STEPS,'eps',EPS, ...
                          'drift_freq',MF,'out_dir',out_dir);
    meta.physics = struct('diffusion_coeff_nu',nu,'advection_coeff',1.0, ...
                          'drift_frequency_m',MF,'drift_term',drift);
    meta.derived = struct('dense_dof',DENSE,'grid_n',N);
    meta.outcome = struct('halted',logical(halted),'steps_completed',N_DONE, ...
                          'final_dof',final_dof,'final_err',final_err,'final_ranks',rstr);
    fid = fopen(fullfile(results_dir, 'tt_meta.json'), 'w');   % distinct from GTN meta.json
    fprintf(fid, '%s', jsonencode(meta, 'PrettyPrint', true));
    fclose(fid);
    fprintf('  wrote %s\n', fullfile(results_dir, 'tt_meta.json'));
end
