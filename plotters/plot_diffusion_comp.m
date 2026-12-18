function plot_diffusion_comp()
% plot_diffusion_comp.m  -  4D heat equation comparison figure: GTN-BB against TT.
%
% Reads (relative to plotters/):
%   ../results/diffusion_comp/gtn_results.csv   (GTN-BB)
%   ../results/diffusion_comp/tt_results.csv    (TT)
%
% Writes ../figures/diffusion_comp.{eps,png}  (1x3 tiled: DoF / time / error vs t),
%
% Usage:
%   matlab -batch "addpath('plotters'); plot_diffusion_comp()"

set(groot, 'defaultTextInterpreter',          'latex');
set(groot, 'defaultLegendInterpreter',        'latex');
set(groot, 'defaultAxesTickLabelInterpreter', 'latex');
set(groot, 'defaultAxesFontSize', 11);

pdir   = fileparts(mfilename('fullpath'));
resdir = fullfile(pdir, '..', 'results');
rdir = fullfile(resdir, 'diffusion_comp');

gtn = readtable(fullfile(rdir, 'gtn_results.csv'));
tt = readtable(fullfile(rdir, 'tt_results.csv'));

% colors
C_GTN = [0.1216 0.4667 0.7059];   % GTN-BB blue
C_TT  = [1.0000 0.4980 0.0549];   % TT orange

fig = figure('Units', 'inches', 'Position', [1 1 7.5 2.5], 'Color', 'w');
tl = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
ga = {'GridLineStyle', ':', 'GridAlpha', 0.25};

% ---------- tile 1: DoF vs t ----------
ax1 = nexttile; hold(ax1, 'on');
h_gtn = line_(ax1, gtn.t,  gtn.gtn_dof,  C_GTN, '-');
h_tt = line_(ax1, tt.t, tt.tt_dof, C_TT, '-');
set(ax1, 'YScale', 'log', ga{:}); grid(ax1, 'on');
xlabel(ax1, '$t$'); ylabel(ax1, '$\mathrm{DoF}$');

% ---------- tile 2: time per step vs t ----------
ax2 = nexttile; hold(ax2, 'on');
dec = @(v) v(1:100:numel(v));     % one sample every 100 steps
line_(ax2, dec(gtn.t),  dec(gtn.gtn_step_time_s),  C_GTN, '-');
line_(ax2, dec(tt.t), dec(tt.tt_step_time_s), C_TT, '-');
set(ax2, 'YScale', 'log', ga{:}); grid(ax2, 'on');
xlabel(ax2, '$t$'); ylabel(ax2, 'time / step (s)');

% ---------- tile 3: relative error vs t ----------
ax3 = nexttile; hold(ax3, 'on');
line_(ax3, gtn.t,  gtn.gtn_err,  C_GTN, '-');
line_(ax3, tt.t, tt.tt_err, C_TT, '-');
set(ax3, 'YScale', 'log', ga{:}); grid(ax3, 'on');
xlabel(ax3, '$t$');
ylabel(ax3, '$\|p - \tilde{p}\|_2 / \|p\|_2$');

% ---------- shared legend ----------
handles = [h_gtn h_tt];
labels  = {'GTN-BB', 'TT'};
lg = legend(handles, labels, 'Orientation', 'horizontal', 'Box', 'off');
lg.Layout.Tile = 'south';

base = 'diffusion_comp';
figdir = fullfile(pdir, '..', 'figures');
if ~exist(figdir, 'dir'); mkdir(figdir); end
exportgraphics(fig, fullfile(figdir, [base '.eps']), 'ContentType', 'vector');
exportgraphics(fig, fullfile(figdir, [base '.png']), 'Resolution', 200);
fprintf('Wrote %s.{eps,png}\n', fullfile(figdir, base));
end

% time series; markers when there are only a few points
function h = line_(ax, x, y, col, ls)
if numel(x) <= 3
    h = plot(ax, x, y, [ls 'o'], 'Color', col, 'MarkerFaceColor', col, ...
             'LineWidth', 1.0, 'MarkerSize', 5);
else
    h = plot(ax, x, y, ls, 'Color', col, 'LineWidth', 1.0);
end
end
