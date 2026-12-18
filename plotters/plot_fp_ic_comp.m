function plot_fp_ic_comp(out_dir)
% plot_fp_ic_comp.m — fp_ic_comp: static eps-sweep of the 4D Fokker-Planck
% initial condition (GTN-BB, FCTN, TT, HT).
%
% Reads <out_dir>/{gtn_results.csv, fctn_results.csv, tt_results.csv,
% ht_results.csv, metadata.json} (rows with eps <= 1e-12 are dropped) and
% writes ../figures/<basename of out_dir>.{eps,png}:
%
%   tile 1 — DoF                                 with dashed "dense"
%   tile 2 — time (s)
%   tile 3 — ||X - tildeX||_F / ||X||_F          with dashed y = eps
%   Shared bottom legend {GTN-BB, FCTN, TT, HT}.
%
% Usage:
%   matlab -batch "addpath('plotters'); plot_fp_ic_comp('results/fp_ic_comp')"
% then  python3 plotters/fix_eps_halfscale.py figures/fp_ic_comp.eps

% LaTeX rendering
set(groot, 'defaultTextInterpreter',          'latex');
set(groot, 'defaultLegendInterpreter',        'latex');
set(groot, 'defaultAxesTickLabelInterpreter', 'latex');
set(groot, 'defaultAxesFontSize', 11);

% load results and metadata
gtn_csv   = fullfile(out_dir, 'gtn_results.csv');      % GTN-BB
fctn_csv  = fullfile(out_dir, 'fctn_results.csv');     % FCTN
tt_csv    = fullfile(out_dir, 'tt_results.csv');       % TT
ht_csv    = fullfile(out_dir, 'ht_results.csv');       % HT
meta_path = fullfile(out_dir, 'metadata.json');
for p = {gtn_csv, fctn_csv, tt_csv, ht_csv, meta_path}
    if ~exist(p{1}, 'file')
        error('missing: %s', p{1});
    end
end

gtn_tbl  = readtable(gtn_csv);
fctn_tbl = readtable(fctn_csv);
tt_tbl   = readtable(tt_csv);
ht_tbl   = readtable(ht_csv);
meta     = jsondecode(fileread(meta_path));
N         = meta.params.N;
if isfield(meta.params, 'd'); D = meta.params.d; else; D = 4; end
DENSE_DOF = N^D;

% keep eps > 1e-11
EPS_FLOOR = 1e-11;
gtn_tbl  = gtn_tbl (gtn_tbl.eps  > EPS_FLOOR, :);
fctn_tbl = fctn_tbl(fctn_tbl.eps > EPS_FLOOR, :);
tt_tbl   = tt_tbl  (tt_tbl.eps   > EPS_FLOOR, :);
ht_tbl   = ht_tbl  (ht_tbl.eps   > EPS_FLOOR, :);

% sort by decreasing eps
gtn_tbl  = sortrows(gtn_tbl,  'eps', 'descend');
fctn_tbl = sortrows(fctn_tbl, 'eps', 'descend');
tt_tbl   = sortrows(tt_tbl,   'eps', 'descend');
ht_tbl   = sortrows(ht_tbl,   'eps', 'descend');

% colors
C_GTN   = [0.1216 0.4667 0.7059];   % GTN-BB blue
C_FCTN  = [0.8392 0.1529 0.1569];   % FCTN red
C_TT    = [1.0000 0.4980 0.0549];   % TT orange
C_HT    = [0.1725 0.6275 0.1725];   % HT green
C_DENSE = [0.4    0.4    0.4   ];

% figure
fig = figure('Units', 'inches', 'Position', [1 1 7.5 2.5], 'Color', 'w');
tl = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

[~, base] = fileparts(out_dir);

grid_args = {'GridLineStyle', ':', 'GridAlpha', 0.25, ...
             'MinorGridLineStyle', ':', 'MinorGridAlpha', 0.12};

% ---------- tile 1: DoF ----------
ax1 = nexttile;
hold(ax1, 'on');
h_gtn  = panel_(ax1, gtn_tbl.eps,  gtn_tbl.dof,  C_GTN,  'o');
h_fctn = panel_(ax1, fctn_tbl.eps, fctn_tbl.dof, C_FCTN, 'v');
h_tt   = panel_(ax1, tt_tbl.eps,   tt_tbl.dof,   C_TT,   's');
h_ht   = panel_(ax1, ht_tbl.eps,   ht_tbl.dof,   C_HT,   '^');
yline(ax1, DENSE_DOF, '--', 'Color', C_DENSE, 'LineWidth', 0.75);
set(ax1, 'XScale', 'log', 'YScale', 'log', 'XDir', 'reverse', grid_args{:});
grid(ax1, 'on');
yl = ylim(ax1); dt = 10.^(ceil(log10(yl(1))):floor(log10(yl(2))));
set(ax1, 'YTick', dt, 'YTickLabel', arrayfun(@(e) sprintf('$10^{%d}$', round(log10(e))), dt, 'UniformOutput', false));
text(ax1, min(gtn_tbl.eps), DENSE_DOF, ' dense', 'Interpreter', 'latex', ...
     'FontSize', 7, 'Color', C_DENSE, 'VerticalAlignment', 'bottom', ...
     'HorizontalAlignment', 'left');
xlabel(ax1, '$\varepsilon$');
ylabel(ax1, '$\mathrm{DoF}$');

% ---------- tile 2: time ----------
ax2 = nexttile;
hold(ax2, 'on');
panel_(ax2, gtn_tbl.eps,  gtn_tbl.time_s,  C_GTN,  'o');
panel_(ax2, fctn_tbl.eps, fctn_tbl.time_s, C_FCTN, 'v');
panel_(ax2, tt_tbl.eps,   tt_tbl.time_s,   C_TT,   's');
panel_(ax2, ht_tbl.eps,   ht_tbl.time_s,   C_HT,   '^');
set(ax2, 'XScale', 'log', 'YScale', 'log', 'XDir', 'reverse', grid_args{:});
grid(ax2, 'on');
xlabel(ax2, '$\varepsilon$');
ylabel(ax2, 'time (s)');

% ---------- tile 3: relative error ----------
ax3 = nexttile;
hold(ax3, 'on');
panel_(ax3, gtn_tbl.eps,  gtn_tbl.rel_err,  C_GTN,  'o');
panel_(ax3, fctn_tbl.eps, fctn_tbl.rel_err, C_FCTN, 'v');
panel_(ax3, tt_tbl.eps,   tt_tbl.rel_err,   C_TT,   's');
panel_(ax3, ht_tbl.eps,   ht_tbl.rel_err,   C_HT,   '^');
all_eps = unique([gtn_tbl.eps; fctn_tbl.eps; tt_tbl.eps; ht_tbl.eps]);
h_yeps = loglog(ax3, all_eps, all_eps, '--', ...
                'Color', C_DENSE, 'LineWidth', 0.75);
set(ax3, 'XScale', 'log', 'YScale', 'log', 'XDir', 'reverse', grid_args{:});
grid(ax3, 'on');
yl = ylim(ax3); dt = 10.^(ceil(log10(yl(1))):2:floor(log10(yl(2))));
set(ax3, 'YTick', dt, 'YTickLabel', arrayfun(@(e) sprintf('$10^{%d}$', round(log10(e))), dt, 'UniformOutput', false));
xlabel(ax3, '$\varepsilon$');
ylabel(ax3, ...
   '$\|\mathcal{X} - \tilde{\mathcal{X}}\|_F / \|\mathcal{X}\|_F$');
legend(ax3, h_yeps, {'$y = \varepsilon$'}, ...
       'Location', 'northeast', 'Box', 'off');

% ---------- shared legend ----------
lg = legend([h_gtn h_fctn h_tt h_ht], ...
            {'GTN-BB', 'FCTN', 'TT', 'HT'}, ...
            'Orientation', 'horizontal', 'Box', 'off');
lg.Layout.Tile = 'south';

% save as .eps and .png, named after the results folder
figdir = fullfile(fileparts(mfilename('fullpath')), '..', 'figures');
if ~exist(figdir, 'dir'); mkdir(figdir); end
exportgraphics(fig, fullfile(figdir, [base '.eps']), 'ContentType', 'vector');
exportgraphics(fig, fullfile(figdir, [base '.png']), 'Resolution', 200);
fprintf('Wrote %s.{eps,png}\n', fullfile(figdir, base));
end


% line with filled markers
function h = panel_(ax, x, y, col, mk)
h = loglog(ax, x, y, ['-' mk], 'Color', col, ...
           'MarkerFaceColor', col, 'LineWidth', 0.75, 'MarkerSize', 4);
end
