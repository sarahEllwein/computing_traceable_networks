function plot_diffusion_gtn_err_marg(pair)
% plot_diffusion_gtn_err_marg.m  -  marginals of the GTN-BB and dense solutions of the
% 4D heat equation (diffusion_comp) and their pointwise difference, for one coupled pair.
%
% Reads results/diffusion_comp/gtn_marg_frames.mat.
%
% Writes ../figures/diffusion_gtn_err_marg.{eps,png}:
%   3x3 grid, one column per time snapshot.
%   Row 1: GTN-BB solution marginal; Row 2: dense solution marginal;
%   Row 3: pointwise error |m_GTN - m_dense|.
%   Every panel has its own color scale and colorbar.
%
%
% Usage: matlab -batch "addpath('plotters'); plot_diffusion_gtn_err_marg('x0x2')"

if nargin < 1; pair = 'x0x2'; end

set(groot, 'defaultTextInterpreter',          'latex');
set(groot, 'defaultLegendInterpreter',        'latex');
set(groot, 'defaultAxesTickLabelInterpreter', 'latex');
set(groot, 'defaultAxesFontSize', 10);

pdir   = fileparts(mfilename('fullpath'));
mdir   = fullfile(pdir, '..', 'results', 'diffusion_comp');
figdir = fullfile(pdir, '..', 'figures'); if ~exist(figdir,'dir'); mkdir(figdir); end

S = load(fullfile(mdir, 'gtn_marg_frames.mat'));
t = double(S.t(:)); N = double(S.N); xj = 2*pi*(0:N-1)/N; xjp = [xj, 2*pi];
if strcmp(pair, 'x0x2')
    D = double(S.m02_dense); G = double(S.m02_gtn); labs = {'$x_1$','$x_3$'};
else
    D = double(S.m13_dense); G = double(S.m13_gtn); labs = {'$x_2$','$x_4$'};
end
frame = @(M,f) squeeze(M(f,:,:));

% normalise to unit mass
mass0 = sum(D(1,:), 'all') * (2*pi/N)^2;
D = D / mass0; G = G / mass0;

% snapshot frames
snap_t = [0.01 0.2 0.8]; fsel = zeros(1,3);
for j = 1:3
    dsel = abs(t - snap_t(j)); dsel(t < 0.004) = inf;
    [~, fsel(j)] = min(dsel);
end
R = cell(1,3); ce = 0;
for j = 1:3
    f = fsel(j);
    R{j} = abs(frame(G,f) - frame(D,f));
    ce = max(ce, max(R{j}, [], 'all'));
end
if ce == 0; ce = 1e-12; end

% figure
fig = figure('Units','inches','Position',[1 1 6.5 5.3],'Color','w');
tl = tiledlayout(fig, 3, 3, 'TileSpacing','tight','Padding','tight');
rowlab = {'GTN-BB', 'Full', 'Pointwise Error'};
for row = 1:3
    for j = 1:3
        f = fsel(j);
        ax = nexttile((row-1)*3 + j);
        if row == 1; M = frame(G,f); elseif row == 2; M = frame(D,f); else; M = R{j}; end
        P = M.'; P = [P, P(:,1); P(1,:), P(1,1)];
        imagesc(ax, xjp, xjp, P); set(ax,'YDir','normal'); axis(ax,'square');
        if row <= 2
            colormap(ax, parula);
        else
            colormap(ax, hot);
            mx = max(M, [], 'all');
            if mx <= 0; clim(ax, [0 1e-12]);
            else;       clim(ax, [0 mx]); end
        end
        cb = colorbar(ax); cb.FontSize = 8;
        if row == 1; title(ax, sprintf('$t=%.2f$', t(f)), 'FontSize', 10); end
        xlabel(ax, labs{1});
        if j == 1; ylabel(ax, {rowlab{row}; labs{2}}, 'Interpreter','latex');
        else;      ylabel(ax, labs{2}); end
        set(ax,'XTick',[0 pi 2*pi],'XTickLabel',{'$0$','$\pi$','$2\pi$'}, ...
               'YTick',[0 pi 2*pi],'YTickLabel',{'$0$','$\pi$','$2\pi$'}, ...
               'TickLabelInterpreter','latex', ...
               'FontSize',8,'LabelFontSizeMultiplier',1.25);
        xlim(ax,[0 2*pi]); ylim(ax,[0 2*pi]);
    end
end
base = fullfile(figdir, 'diffusion_gtn_err_marg');
exportgraphics(fig, [base '.eps'], 'ContentType','vector');
exportgraphics(fig, [base '.png'], 'Resolution', 200);
fprintf('Wrote %s.{eps,png}\n', base); close(fig);
end
