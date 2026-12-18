function plot_fp_comp()
% plot_fp_comp.m  -  4D Fokker-Planck comparison figures: GTN-BB against TT
% as functions of time t.
%
% Reads (relative to plotters/; TT optional):
%   ../results/fp_comp/gtn_results.csv   (GTN-BB)
%   ../results/fp_comp/tt_results.csv    (TT)
%
% Writes ../figures/fp_comp_metrics.{eps,png}      (DoF and time per step vs t)
%        ../figures/fp_comp_err_metrics.{eps,png}  (relative L2 error and mass error vs t)
%
% Usage:
%   matlab -batch "addpath('plotters'); plot_fp_comp()"

set(groot, 'defaultTextInterpreter',          'latex');
set(groot, 'defaultLegendInterpreter',        'latex');
set(groot, 'defaultAxesTickLabelInterpreter', 'latex');
set(groot, 'defaultAxesFontSize', 11);

pdir = fileparts(mfilename('fullpath'));
rdir = fullfile(pdir, '..', 'results', 'fp_comp');

gtn = readtable(fullfile(rdir, 'gtn_results.csv'));
[tt, has_tt] = try_read(fullfile(rdir, 'tt_results.csv'));

C_GTN = [0.1216 0.4667 0.7059];   % GTN-BB - blue
C_TT  = [1.0000 0.4980 0.0549];   % TT     - orange

figdir = fullfile(pdir, '..', 'figures');
if ~exist(figdir, 'dir'); mkdir(figdir); end
ga = {'GridLineStyle', ':', 'GridAlpha', 0.25};
dec = @(v) v(1:100:numel(v));     % time per step: one sample every 100 steps

% ---------------- figure 1: DoF and time per step ----------------
fig = figure('Units', 'inches', 'Position', [1 1 7.0 3.0], 'Color', 'w');
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax1 = nexttile; hold(ax1, 'on');
h_gtn = line_(ax1, gtn.t, gtn.gtn_dof, C_GTN, '-');
h_tt = [];
if has_tt; h_tt = line_(ax1, tt.t, tt.tt_dof, C_TT, '-'); end
set(ax1, 'YScale', 'log', ga{:}); grid(ax1, 'on');
xlabel(ax1, '$t$'); ylabel(ax1, '$\mathrm{DoF}$');

ax2 = nexttile; hold(ax2, 'on');
line_(ax2, dec(gtn.t), dec(gtn.gtn_step_time_s), C_GTN, '-');
if has_tt; line_(ax2, dec(tt.t), dec(tt.tt_step_time_s), C_TT, '-'); end
set(ax2, 'YScale', 'log', ga{:}); grid(ax2, 'on');
xlabel(ax2, '$t$'); ylabel(ax2, 'time / step (s)');

[handles, labels] = legend_entries(h_gtn, h_tt, has_tt);
lg = legend(handles, labels, 'Orientation', 'horizontal', 'Box', 'off', 'NumColumns', 2);
lg.Layout.Tile = 'south';
base = 'fp_comp_metrics';
exportgraphics(fig, fullfile(figdir, [base '.eps']), 'ContentType', 'vector');
exportgraphics(fig, fullfile(figdir, [base '.png']), 'Resolution', 200);
fprintf('Wrote %s.{eps,png}\n', fullfile(figdir, base));
close(fig);

% ---------------- figure 2: relative error and mass error ----------------
fig = figure('Units', 'inches', 'Position', [1 1 7.0 3.0], 'Color', 'w');
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax3 = nexttile; hold(ax3, 'on');
h_gtn = line_(ax3, gtn.t, gtn.gtn_err, C_GTN, '-');
h_tt = [];
if has_tt; h_tt = line_(ax3, tt.t, tt.tt_err, C_TT, '-'); end
set(ax3, 'YScale', 'log', ga{:}); grid(ax3, 'on');
xlabel(ax3, '$t$'); ylabel(ax3, '$\|p - \tilde{p}\|_2 / \|p\|_2$');

ax4 = nexttile; hold(ax4, 'on');
line_(ax4, gtn.t, abs(gtn.gtn_mass - 1), C_GTN, '-');
if has_tt; line_(ax4, tt.t, abs(tt.tt_mass - 1), C_TT, '-'); end
set(ax4, 'YScale', 'log', ga{:}); grid(ax4, 'on');
xlabel(ax4, '$t$'); ylabel(ax4, '$|\,1 - \|p\|_{L_1}\,|$');

[handles, labels] = legend_entries(h_gtn, h_tt, has_tt);
lg = legend(handles, labels, 'Orientation', 'horizontal', 'Box', 'off', 'NumColumns', 2);
lg.Layout.Tile = 'south';
base = 'fp_comp_err_metrics';
exportgraphics(fig, fullfile(figdir, [base '.eps']), 'ContentType', 'vector');
exportgraphics(fig, fullfile(figdir, [base '.png']), 'Resolution', 200);
fprintf('Wrote %s.{eps,png}\n', fullfile(figdir, base));
close(fig);
end

% =====================================================================
function [T, ok] = try_read(p)
ok = exist(p, 'file') == 2;
if ok; T = readtable(p); ok = height(T) > 0; else; T = table(); end
end

function [handles, labels] = legend_entries(h_gtn, h_tt, has_tt)
handles = h_gtn; labels = {'GTN-BB'};
if has_tt; handles = [handles h_tt]; labels = [labels {'TT'}]; end
end

function h = line_(ax, x, y, col, ls)
if numel(x) <= 3
    h = plot(ax, x, y, [ls 'o'], 'Color', col, 'MarkerFaceColor', col, ...
             'LineWidth', 1.0, 'MarkerSize', 5);
else
    h = plot(ax, x, y, ls, 'Color', col, 'LineWidth', 1.0);
end
end
