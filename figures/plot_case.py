"""Plot the five recorded replay requirements for the Email-Eu worked example."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    root = Path(__file__).resolve().parents[1]
    with (root / 'artifact/results/frontier_rows.csv').open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream)
                if row['dataset'] == 'email-Eu-core-temporal.txt.gz'
                and row['node'] == '904' and row['k'] == '2']
    rows.sort(key=lambda row: float(row['required_copy']))
    assert len(rows) == 5
    baseline = float(rows[0]['scalar_var'])
    free = float(rows[0]['free_copy'])
    ceiling = float(rows[0]['max_copy'])
    x = [100 * float(row['required_copy']) for row in rows]
    assert abs(x[-1] - 100 * ceiling) < 1e-10

    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
    fig, ax = plt.subplots(figsize=(6.05, 2.58), layout='constrained')
    ax.axvspan(0, 100 * free, color='#e4f1ed', zorder=0)
    ax.axvline(100 * free, color='#477362', lw=1, ls=':')
    ax.plot([0, 100 * free], [0, 0], lw=1.4, color='#276654', zorder=1)
    ax.text(100 * free - .5, 12.9, 'Minimum variance attainable',
            ha='right', va='top', fontsize=8, color='#285d4d')
    for key, label, marker, color, size in [
            ('uniform_var', 'Uniform reservation', 's', '#ad531e', 6.6),
            ('lp_var', 'Optimal allocation', 'o', '#173d66', 3.8)]:
        excess = [100 * (float(row[key]) / baseline - 1) for row in rows]
        ax.plot(x, excess, linestyle='none', marker=marker, color=color,
                markersize=size, markerfacecolor='none' if marker == 's' else color,
                markeredgewidth=1.2, label=label)
    ax.set(xlim=(-.9, 31.1), ylim=(-1.1, 14.2), xlabel='Required whole-batch replay probability',
           ylabel='Increase in variance')
    ax.set_xticks([0, 7.5, 15, 20, 22.5, 30], ['0%', '7.5%', '15%', '20%', '22.5%', '30%'])
    ax.set_yticks([0, 3, 6, 9, 12])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=3)
    ax.grid(axis='y', lw=.45, color='#cbd1d3', zorder=0)
    ax.legend(loc='upper left', bbox_to_anchor=(0, 1.22), ncols=2,
              frameon=False, handletextpad=.4, columnspacing=1.6, fontsize=8.5)
    fig.savefig(root / 'figures/case-frontier.pdf', metadata={'Title': 'Replay requirements for Email-Eu sender 904'})
    plt.close(fig)


if __name__ == '__main__':
    main()
