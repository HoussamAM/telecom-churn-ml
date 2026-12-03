"""Create report figures from saved experiment outputs, without fitting models.

Written for this project with OpenAI Codex assistance. Run from the project root:
    python -m src.report_figures
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def plot_training_performance():
    """Plot only training rows, explicitly identifying evaluation on fitted records."""
    metrics = pd.read_csv(ROOT / 'outputs/metrics.csv')
    names = ['dummy', 'logistic', 'forest']
    train = metrics.loc[metrics.partition.eq('train')].set_index('model').loc[names]
    columns = ['average_precision', 'precision', 'recall', 'f1']
    values = train[columns].to_numpy()
    if values.shape != (3, 4) or not np.isfinite(values).all():
        raise ValueError('Expected one complete training-metric row per model.')
    if ((values < 0) | (values > 1)).any():
        raise ValueError('Training scores must be between zero and one.')

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(10, 5))
    x, width = np.arange(len(columns)), 0.24
    for offset, name, label, color in zip(
        [-1, 0, 1], names, ['Dummy prior', 'Logistic regression', 'Random forest'],
        ['#8b949e', '#264653', '#e76f51']
    ):
        bars = ax.bar(x + offset * width, train.loc[name, columns].astype(float),
                      width, label=label, color=color)
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8)
    ax.set(xticks=x, xticklabels=['Average precision', 'Precision', 'Recall', 'F1'],
           ylabel='Score', ylim=(0, 1.16),
           title='Training-set fit — evaluated on records used for fitting')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    fig.text(0.5, 0.015,
             '2,500 training records | Classification threshold: 0.5 | Not held-out performance',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    destination = ROOT / 'outputs/figures/training_performance.png'
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    print(destination)


if __name__ == '__main__':
    plot_training_performance()
