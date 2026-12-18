function plot_spotlight()
% plot_spotlight.m  -  DoF of GTN-BB and TT for the 4D initial condition: static
% decomposition vs eps (left, results/fp_ic_comp) and 4D heat equation vs t
% (right, results/diffusion_comp).
%
% Writes ../figures/spotlight.{eps,png}
%
% Usage: matlab -batch "addpath('plotters'); plot_spotlight()"

set(groot, 'defaultTextInterpreter',          'latex');
set(groot, 'defaultLegendInterpreter',        'latex');
set(groot, 'defaultAxesTickLabelInterpreter', 'latex');
set(groot, 'defaultAxesFontSize', 10);

pdir = fileparts(mfilename('fullpath'));
rs = fullfile(pdir, '..', 'results', 'fp_ic_comp');
rd = fullfile(pdir, '..', 'results', 'diffusion_comp');
Gs = readtable(fullfile(rs, 'gtn_results.csv'));
Ts = readtable(fullfile(rs, 'tt_results.csv'));
Gd = readtable(fullfile(rd, 'gtn_results.csv'));
Td = readtable(fullfile(rd, 'tt_results.csv'));

% colors
cG = [0.1216 0.4667 0.7059];   % GTN-BB blue
cT = [1.0000 0.4980 0.0549];   % TT orange

% figure
fig = figure('Units','inches','Position',[1 1 5.0 2.17],'Color','w');
tl = tiledlayout(fig, 1, 2, 'TileSpacing','loose', 'Padding','tight');
ga = {'GridLineStyle',':','GridAlpha',0.25};

% ---------- left: static decomposition, DoF vs eps ----------
ax1 = nexttile; hold(ax1,'on');
hG = plot(ax1, Gs.eps, Gs.dof, '-o', 'Color',cG, 'MarkerFaceColor',cG, 'LineWidth',1.2,'MarkerSize',3.5);
hT = plot(ax1, Ts.eps, Ts.dof, '-s', 'Color',cT, 'MarkerFaceColor',cT, 'LineWidth',1.2,'MarkerSize',3.5);
set(ax1,'XScale','log','YScale','log','XDir','reverse',ga{:}, ...
    'FontSize',10,'LabelFontSizeMultiplier',1, ...
    'YTick',[1e4 1e5 1e6],'YTickLabel',{'$10^4$','$10^5$','$10^6$'}); grid(ax1,'on');
ylim(ax1,[3e3 8e6]);
xlabel(ax1,'$\varepsilon$'); ylabel(ax1,'$\mathrm{DoF}$');

% ---------- right: heat equation, DoF vs t ----------
ax2 = nexttile; hold(ax2,'on');
plot(ax2, Gd.t, Gd.gtn_dof, '-', 'Color',cG, 'LineWidth',1.2);
plot(ax2, Td.t, Td.tt_dof,  '-', 'Color',cT, 'LineWidth',1.2);
set(ax2,'YScale','log',ga{:}, ...
    'FontSize',10,'LabelFontSizeMultiplier',1, ...
    'YTick',[1e4 1e5 1e6],'YTickLabel',{'$10^4$','$10^5$','$10^6$'}); grid(ax2,'on');
ylim(ax2,[3e3 8e6]);
xlabel(ax2,'$t$'); ylabel(ax2,'$\mathrm{DoF}$');

% ---------- shared legend ----------
lg = legend(ax1, [hG hT], {'GTN-BB','TT'}, 'Orientation','horizontal', 'Box','off', 'FontSize', 10);
lg.Layout.Tile = 'south';

% save as .eps and .png
figdir = fullfile(pdir, '..', 'figures');
exportgraphics(fig, fullfile(figdir, 'spotlight.eps'), 'ContentType','vector');
exportgraphics(fig, fullfile(figdir, 'spotlight.png'), 'Resolution',200);
fprintf('Wrote %s\n', fullfile(figdir, 'spotlight.{eps,png}'));
close(fig);
end
