"""Draw the saved ΛCDM and w0wa 3×2pt accuracy banks from their records."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from test_w0wa_accuracy import lcdm_record


HERE = Path(__file__).resolve().parent

# Figure style of the whole notebook: the shared plotting functions never change
# rcParams, so these lines set every font, tick and grid default.
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'pdf'


def draw(w0wa_path, output):
    records = [lcdm_record(), json.loads(w0wa_path.read_text())]
    if records[1]['model_label'] != 'w0wa 3x2pt':
        raise ValueError('The second record must be the w0wa 3×2pt result')
    score_arrays = []
    for record in records:
        focused = record['points']['focused']
        broad = record['points']['broad']
        selected = record['selected']
        focused_scores = np.asarray(record['focused_delta_chi2'][selected])
        broad_scores = np.asarray(record['broad']['selected']['delta_chi2'])
        # the LCDM record has 50 broad and held points, the w0wa record 25
        if len(focused) != 25 or len(broad) not in (25, 50):
            raise ValueError('Each model needs 25 focused and 25 or 50 broad points')
        if (25,) != focused_scores.shape or (len(broad),) != broad_scores.shape:
            raise ValueError('Each model needs one score per plotted point')
        for group in (focused, broad):
            if any(not np.isfinite(point['omegam']) or
                   not np.isfinite(point['As_1e9']) for point in group):
                raise ValueError('The plotted parameters must be finite')
        for score in (focused_scores, broad_scores):
            if not np.isfinite(score).all() or (score < 0).any():
                raise ValueError('Prediction distances must be finite and nonnegative')
        score_arrays.extend((focused_scores, broad_scores))

    all_scores = np.concatenate(score_arrays)
    floor = max(min(float(all_scores.min()), 0.2) / 3, 1.e-12)
    ceiling = max(float(all_scores.max()), 0.2) * 3
    norm = LogNorm(vmin=1.e-4, vmax=1.)
    fig, axes = plt.subplots(2, 2, figsize=(11.25, 8.34), constrained_layout=True)
    for row, record in enumerate(records):
        focused = record['points']['focused']
        broad = record['points']['broad']
        selected = record['selected']
        focused_scores = np.asarray(record['focused_delta_chi2'][selected])
        broad_scores = np.asarray(record['broad']['selected']['delta_chi2'])
        broad_label = record.get('broad_label', 'Broad prior')
        axes[row, 0].scatter(
            [point['omegam'] for point in broad], np.maximum(broad_scores, floor),
            c=broad_scores, norm=norm, cmap='viridis', marker='o',
            label=broad_label + ' (MCMC)')
        if 'post' in record['broad']:
            post_scores = np.asarray(record['broad']['post']['delta_chi2'])
            if (post_scores.shape != (len(broad),) or not np.isfinite(post_scores).all()
                    or (post_scores < 0).any()):
                raise ValueError('Postprocessing scores need one finite nonnegative value per broad point')
            axes[row, 0].scatter(
                [point['omegam'] for point in broad], np.maximum(post_scores, floor),
                c=post_scores, norm=norm, cmap='viridis', marker='s',
                label='Broad prior (postprocess)')
        axes[row, 0].scatter(
            [point['omegam'] for point in focused], np.maximum(focused_scores, floor),
            c=focused_scores, norm=norm, cmap='viridis', marker='^',
            label='Fisher-focused (MCMC)')
        for points, scores, marker in ((broad, broad_scores, 'o'),
                                      (focused, focused_scores, '^')):
            colored = axes[row, 1].scatter(
                [point['omegam'] for point in points],
                [point['As_1e9'] for point in points],
                c=scores, norm=norm, cmap='viridis', marker=marker)
        for probability, style in (('68', '-'), ('95', '--')):
            contour = np.asarray(record['omega_as_contours'][probability])
            if contour.ndim != 2 or contour.shape[1] != 2:
                raise ValueError('A Fisher contour must have two coordinates')
            axes[row, 1].plot(contour[:, 0], contour[:, 1], color='black',
                              linewidth=1.8, linestyle=style)
        axes[row, 0].axhline(0.2, color='black', linestyle='--')
        axes[row, 0].set_yscale('log')
        axes[row, 0].set_ylim(floor, ceiling)
        axes[row, 0].set_ylabel(r'$\Delta\chi^2$', fontsize=24)
        axes[row, 0].set_title(
            r'$\Lambda$CDM 3×2pt' if row == 0 else r'$w_0w_a$CDM 3×2pt',
            fontsize=19)
        axes[row, 1].set_ylabel(r'$10^9 A_s$', fontsize=24)
        for axis in axes[row]:
            axis.set_xlabel(r'$\Omega_m$', fontsize=24)
            axis.tick_params(axis='both', labelsize=19)
        legend = axes[row, 0].legend(loc='lower center', bbox_to_anchor=(.5, 1.06),
                                     frameon=False, fontsize=12, ncol=3)
        fig.canvas.draw()
        if legend.get_window_extent().overlaps(axes[row, 0].get_window_extent()):
            raise ValueError('Legend overlaps the score panel')
    fig.colorbar(colored, ax=axes[:, 1], label=r'$\Delta\chi^2$', extend='both')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--w0wa-record', type=Path,
                        default=HERE / 'w0wa_accuracy/3x2pt/results.json')
    parser.add_argument('--output', type=Path,
                        default=HERE / 'w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png')
    args = parser.parse_args()
    draw(args.w0wa_record, args.output)
