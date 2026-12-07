#!/usr/bin/env python3
"""Plot measured compute time and the cost of host/device transfers."""

import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--tile', type=int, choices=[8, 16, 32], default=16)
    parser.add_argument('--out', type=Path, default=Path('results/figures'))
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with args.csv.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(row['verified'] != 'true' for row in rows):
        raise ValueError('CSV must contain successful, verified benchmark rows')
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for name, label in [('serial', 'Serial CPU'), ('naive', 'Naive CUDA'), ('tiled', 'Tiled CUDA')]:
        selected = sorted([r for r in rows if r['implementation'] == name and
                           (name == 'serial' or int(r['tile']) == args.tile)], key=lambda r: int(r['n']))
        if not selected:
            raise ValueError(f'No {name} data for tile {args.tile}')
        x = [int(r['n']) for r in selected]
        axes[0].plot(x, [float(r['compute_ms']) for r in selected], 'o-', label=label)
        if name != 'serial':
            axes[1].plot(x, [float(r['compute_ms']) for r in selected], 'o-', label=f'{label}: kernel')
            axes[1].plot(x, [float(r['transfer_inclusive_ms']) for r in selected], 's--',
                         label=f'{label}: H2D + kernel + D2H')
    for ax in axes:
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xlabel('Matrix dimension N')
        ax.set_ylabel('Mean execution time (ms)')
        ax.grid(True, which='both', alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_title(f'Compute time (tile {args.tile})')
    axes[1].set_title('Transfer-inclusive comparison (excludes allocation)')
    fig.savefig(args.out / f'timing-tile-{args.tile}.png', dpi=180)
    fig.savefig(args.out / f'timing-tile-{args.tile}.svg')


if __name__ == '__main__':
    main()
