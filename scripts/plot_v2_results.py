"""Plot measured V2 mechanism overhead; never fill missing experiments with zeros."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scalability', type=Path, default=Path('results/v2_controls/scalability.json'))
    parser.add_argument('--out', type=Path, default=Path('results/v2_figures'))
    args = parser.parse_args()
    data = json.loads(args.scalability.read_text())
    if not data.get('complete') or data.get('evidence_kind') != 'executed_synthetic_mechanism_controls':
        raise ValueError('Only a complete measured scalability record can be plotted')
    groups = defaultdict(list)
    for row in data['graph_scaling']: groups[row['lines']].append(row)
    sizes = sorted(groups)
    fig, ax = plt.subplots(figsize=(7, 4.3), layout='constrained')
    for key, label in [('parse_seconds', 'Dependency extraction'), ('closure_certificate_seconds', 'Closure + explicit witnesses'),
                       ('verification_seconds', 'Independent witness check')]:
        samples = [[r[key] for r in groups[n]] for n in sizes]
        medians = [statistics.median(s) for s in samples]
        ax.errorbar(sizes, medians, yerr=[[m-min(s) for m,s in zip(medians,samples)],
                                         [max(s)-m for m,s in zip(medians,samples)]],
                    marker='o', capsize=3, label=label)
    ax.set(xscale='log', yscale='log', xlabel='Synthetic artifact lines', ylabel='Measured seconds',
           title='ScopeLock V2: CPU mechanism overhead')
    ax.grid(True, which='major', alpha=.2); ax.legend(frameon=False)
    fig.text(.02, -.035, 'Medians and min–max across timing repeats; no LLM inference or industrial deployment.', fontsize=8)
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ('svg', 'png'):
        fig.savefig(args.out/('cpu_scalability.'+ext), dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__': main()
