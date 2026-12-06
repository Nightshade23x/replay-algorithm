"""Render README-only figures from archived results; never run simulations.

Usage from repository root:
    python generate_readme_figures.py
    python generate_readme_figures.py --update-readme
"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'final_comparison_v2'
OUT = ROOT / 'docs' / 'figures'
ORDER = ['random', 'proportional_popularity', 'greedy_popularity',
         'cf_e00', 'cf_e10', 'cf_e20']
LABELS = ['Random', 'Proportional popularity', 'Greedy popularity',
          'CF (ε = 0)', 'CF (ε = 0.10)', 'CF (ε = 0.20)']
COLORS = ['#64748b', '#d97706', '#b45309', '#1e40af', '#2563eb', '#60a5fa']
INK = '#172b43'
MUTED = '#475569'
GRID = '#e2e8f0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.labelsize': 11, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': INK,
                     'text.color': INK, 'figure.facecolor': 'white',
                     'axes.facecolor': 'white', 'savefig.facecolor': 'white'})


def load(path, columns):
    df = pd.read_csv(path)
    required = {'algorithm', *columns}
    if not required.issubset(df.columns):
        raise ValueError(f'{path}: missing columns {required - set(df.columns)}')
    if len(df) != len(ORDER) or set(df.algorithm) != set(ORDER):
        raise ValueError(f'{path}: expected exactly one row for each of the six algorithms')
    df = df.set_index('algorithm').loc[ORDER, columns].astype(float)
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f'{path}: nonfinite results')
    return df


def metric(df, name):
    mean, low, high = (df[f'{name}_{suffix}'].to_numpy()
                       for suffix in ('mean', 'ci_low', 'ci_high'))
    if np.any(low > mean) or np.any(mean > high):
        raise ValueError(f'{name}: invalid confidence limits')
    return mean, low, high


def errors(mean, low, high):
    return np.vstack((mean-low, high-mean))


def frame(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=.9)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#cbd5e1')
    ax.tick_params(axis='both', length=0, pad=7)


def heading(fig, title, subtitle, note):
    fig.text(.045, .945, title, fontsize=19, weight='bold', va='top')
    fig.text(.045, .865, subtitle, fontsize=11, color=MUTED, va='top')
    fig.text(.045, .045, note, fontsize=9.5, color=MUTED, va='bottom')


def save(fig, filename):
    path = OUT / filename
    fig.savefig(path, dpi=240)
    plt.close(fig)
    print(f'Saved: {path.relative_to(ROOT)}')


def bars(df, name, title, subtitle, xlabel, note, xmax, tick, fmt, filename):
    mean, low, high = metric(df, name)
    if np.any(low < 0) or np.any(high > xmax):
        raise ValueError(f'{name}: data outside configured plot range; inspect before plotting')
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    fig.subplots_adjust(left=.265, right=.865, top=.79, bottom=.18)
    heading(fig, title, subtitle, note)
    pos = np.arange(len(ORDER))
    ax.barh(pos, mean, height=.60, color=COLORS, zorder=2,
            xerr=errors(mean, low, high),
            error_kw={'ecolor': INK, 'elinewidth': 1.5, 'capsize': 4, 'capthick': 1.5})
    ax.set_yticks(pos, labels=LABELS)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_locator(MultipleLocator(tick))
    ax.set_xlabel(xlabel, labelpad=10)
    frame(ax, 'x')
    ax.text(1.035, 1.035, 'Mean', transform=ax.transAxes, fontsize=10,
            color=MUTED, weight='bold', ha='left')
    for i, val in enumerate(mean):
        ax.text(1.035, i, format(val, fmt), transform=ax.get_yaxis_transform(),
                fontsize=11, weight='bold', va='center', ha='left', clip_on=False)
    save(fig, filename)


def tradeoff(df):
    x, xl, xh = metric(df, 'exposure_gini')
    y, yl, yh = metric(df, 'ctr')
    if np.any(xl < 0) or np.any(xh > 1):
        raise ValueError('Exposure Gini interval outside plotting range')
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    fig.subplots_adjust(left=.115, right=.94, top=.79, bottom=.19)
    heading(fig, 'CTR vs exposure inequality',
            'Higher CTR and lower exposure Gini are desirable on these two metrics.',
            'Points: means across 50 worlds. Error bars: pointwise 95% confidence intervals on both axes.')
    offsets = [(10, 8), (10, 8), (-11, 9), (-11, 10), (-11, 8), (-11, 8)]
    markers = ['o', 's', 's', 'D', 'D', 'D']
    for i, label in enumerate(LABELS):
        ax.errorbar(x[i], y[i], xerr=[[x[i]-xl[i]], [xh[i]-x[i]]],
                    yerr=[[y[i]-yl[i]], [yh[i]-y[i]]], fmt=markers[i],
                    color=COLORS[i], ecolor=COLORS[i], markersize=8,
                    markeredgecolor=INK, markeredgewidth=.55,
                    elinewidth=1.5, capsize=3, zorder=3)
        dx, dy = offsets[i]
        ax.annotate(label, (x[i], y[i]), xytext=(dx, dy), textcoords='offset points',
                    ha='left' if dx > 0 else 'right', va='bottom', fontsize=10.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(max(0, min(yl)-.012), min(1, max(yh)+.018))
    ax.xaxis.set_major_locator(MultipleLocator(.2))
    ax.yaxis.set_major_locator(MultipleLocator(.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel('Exposure Gini coefficient', labelpad=10)
    ax.set_ylabel('Simulated click-through rate', labelpad=10)
    frame(ax, 'both')
    save(fig, 'ctr_vs_exposure_gini.png')


def update_readme():
    path = ROOT / 'README.md'
    original = path.read_text(encoding='utf-8-sig')
    updates = [
        ('![Ranking reproducibility](results/final_comparison_v2/figures/05_rank_reproducibility.png)',
         '![Mean pairwise Spearman correlations for six recommendation conditions, with jackknife 95% confidence intervals](docs/figures/rank_reproducibility.png)'),
        ('![CTR versus exposure concentration](results/final_comparison_v2/figures/08_ctr_vs_exposure_gini.png)',
         '![Mean simulated CTR versus exposure Gini for six recommendation conditions, with 95% confidence intervals on both axes](docs/figures/ctr_vs_exposure_gini.png)'),
        ('![Effective catalogue size](results/final_comparison_v2/exposure_diversity/figures/02_effective_catalogue_size.png)',
         '![Mean effective catalogue size for six recommendation conditions, with 95% confidence intervals](docs/figures/effective_catalogue_size.png)'),
        ('| 1% | 50.7% |', '| 1% | 50.75% |'),
        ('| 5% | 62.1% |', '| 5% | 62.05% |'),
        ('| 10% | 73.9% |', '| 10% | 73.85% |'),
    ]
    text = original
    for old, new in updates:
        if text.count(old) == 1:
            text = text.replace(old, new, 1)
        elif old not in text and text.count(new) == 1:
            continue
        else:
            raise ValueError(f'Unexpected README content; no README changes written: {old}')
    archive_note = ('The thesis results are archived at commit '
                    '[`7472356`](https://github.com/Nightshade23x/replay-algorithm/commit/7472356a0d19e353ec4b4f3a81ed1cb4232698d0). '
                    'README figures are presentation-only exports of the archived CSVs. '
                    'Regenerate them with `python generate_readme_figures.py`; the original result files are unchanged.')
    if archive_note not in text:
        anchor = '## Reproducibility Notes\n'
        if text.count(anchor) != 1:
            raise ValueError('Unexpected README heading; no README changes written')
        text = text.replace(anchor, anchor+'\n'+archive_note+'\n', 1)
    if text != original:
        path.write_text(text, encoding='utf-8')
        print('Updated: README.md')
    else:
        print('README.md already up to date')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update-readme', action='store_true', help='also switch the three README image links and document the archive')
    args = parser.parse_args()
    # Validate all inputs before creating any plots.
    repro = load(RESULTS/'reproducibility_ci.csv', [f'rank_correlation_{s}' for s in ('mean','ci_low','ci_high')])
    summary = load(RESULTS/'summary.csv', [f'{m}_{s}' for m in ('exposure_gini','ctr') for s in ('mean','ci_low','ci_high')])
    diversity = load(RESULTS/'exposure_diversity'/'summary.csv', [f'effective_catalogue_size_{s}' for s in ('mean','ci_low','ci_high')])
    OUT.mkdir(parents=True, exist_ok=True)
    bars(repro, 'rank_correlation', 'Ranking reproducibility across worlds',
         'Consistency of final item-popularity rankings across stochastic histories',
         'Mean pairwise Spearman rank correlation',
         '50 worlds per condition; error bars: world-level jackknife 95% confidence intervals.',
         .5, .1, '.3f', 'rank_reproducibility.png')
    tradeoff(summary)
    bars(diversity, 'effective_catalogue_size', 'Effective catalogue size',
         'Equivalent number of uniformly exposed items (500-item catalogue)',
         'Effective number of exposed items',
         '50 worlds per condition; error bars: pointwise 95% confidence intervals.',
         500, 100, '.1f', 'effective_catalogue_size.png')
    if args.update_readme:
        update_readme()
    print('Done. Original experimental outputs were read only.')


if __name__ == '__main__':
    main()
