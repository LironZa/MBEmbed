"""
Pretraining without 10_IL: the figure and the two supplementary tables, from the outputs of
run_and_analyze.py (tests.csv of the tables analysis, cells.csv of the cross-cohort analysis). Formatting only; the statistics are computed there.

  leave_hpp_out_dotplot.{png,tif}  - for each result claimed in Tables 1-2, the advantage over raw (mean paired
                                     difference over the same splits) of the paper's 30% encoder (filled circle) and of
                                     the same model trained without 10_IL (hollow circle)
  supp_table_A.{csv,xlsx}          - the claimed Table 1-2 results: raw / paper encoder / encoder without 10_IL as mean
                                     (SD), the paired difference from raw, the splits in which it beats raw, q, verdict
  supp_table_B.{csv,xlsx}          - the cross-cohort pairs into 10_IL: scores and ratios to raw (descriptive)
Cohorts are labelled as in the manuscript (10_IL, 32_NE, 1000_IL, 1000_US). In the code and the intermediate files the
encoder trained without 10_IL is named 'mask-AE(30%, no HPP)' (NO_HPP); the tables label it 'Encoder without 10_IL'
and the figure 'pretrained without 10_IL'.
Output folder: manuscript_outputs.LEAVE_HPP_OUT_DIR

Usage, from the repository root (after run_and_analyze tables and cross):
    python -m LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.LeaveHPPOut.figure_and_supp_tables
"""
import matplotlib
matplotlib.use('Agg')
import pandas as pd
from matplotlib import pyplot as plt

from LabData.DataAnalyses.MicrobiomeModelling.utils import round_pvals
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction import manuscript_outputs
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.LeaveHPPOut.run_and_analyze import PAPER, NO_HPP, TABLES

OUTPUT_DIR = manuscript_outputs.LEAVE_HPP_OUT_DIR
NAMES = {'age': 'Age', 'bmi': 'BMI', 'total_scan_vat_mass': 'VAT mass', 'is_PPI': 'PPI use', 'gender': 'Sex'}
TABLE_LABELS = {'full': 'Table 1', 'n100': 'Table 2'}
BLUE = '#2a78d6'
FACE = {PAPER: BLUE, NO_HPP: 'white'}   # one colour; filled = paper encoder, hollow = trained without 10_IL
LABELS = {PAPER: 'pretrained on all cohorts (paper)', NO_HPP: 'pretrained without 10_IL'}
INK, MUTED, GRID = '#222222', '#6b7480', '#d9dfe6'


def load_tests():
    tests = []
    for setting, (experiment, _, _) in TABLES.items():
        t = pd.read_csv(OUTPUT_DIR / experiment / 'tests.csv')
        t.insert(0, 'table', TABLE_LABELS[setting])
        tests.append(t)
    return pd.concat(tests, ignore_index=True)


def dotplot(tests):
    labels = [f"{r.table} · {NAMES[r.phenotype]}" + (' (PR-AUC)' if r.metric == 'PR_AUC' else '') for r in tests.itertuples()]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    y = range(len(tests))
    for i, r in tests.iterrows():
        ax.plot([r[f'{PAPER} - raw'], r[f'{NO_HPP} - raw']], [i, i], color=MUTED, linewidth=1.5, zorder=1)
    for model in (PAPER, NO_HPP):
        ax.scatter(tests[f'{model} - raw'], y, s=60, facecolor=FACE[model], edgecolor=BLUE, linewidth=1.8, zorder=3, label=LABELS[model])
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=9, color=INK)
    ax.set_ylim(len(tests) - 0.5, -0.5)
    values = tests[[f'{PAPER} - raw', f'{NO_HPP} - raw']]
    ax.set_xlim(min(-0.005, values.min().min() - 0.005), values.max().max() + 0.008)
    ax.set_xlabel('Mean paired difference from raw abundances\n(Pearson; PR-AUC for PPI use)', fontsize=9, color=INK)
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', labelsize=8, colors=INK)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc='outside upper center', ncol=2, fontsize=8, frameon=False,
               title='30% masked autoencoder', title_fontsize=8)
    manuscript_outputs.save_figure(fig, OUTPUT_DIR / 'leave_hpp_out_dotplot')
    plt.close(fig)


def supp_table_a(tests):
    return pd.DataFrame({
        'Setting': tests.table, 'Phenotype': tests.phenotype.map(NAMES), 'Metric': tests.metric.map({'PR_AUC': 'PR-AUC', 'Pearson': 'Pearson'}),
        'Raw, mean (SD)': [f'{m:.3f} ({s:.3f})' for m, s in zip(tests['raw: mean'], tests['raw: SD'])],
        'Paper encoder, mean (SD)': [f'{m:.3f} ({s:.3f})' for m, s in zip(tests[f'{PAPER}: mean'], tests[f'{PAPER}: SD'])],
        'Encoder without 10_IL, mean (SD)': [f'{m:.3f} ({s:.3f})' for m, s in zip(tests[f'{NO_HPP}: mean'], tests[f'{NO_HPP}: SD'])],
        'Without 10_IL - raw, mean paired difference': [f'{d:+.3f}' for d in tests[f'{NO_HPP} - raw']],
        'Splits without 10_IL > raw': [f'{w} / {n}' for w, n in zip(tests[f'{NO_HPP} > raw (splits)'], tests['splits'])],
        'q (without 10_IL vs raw)': [round_pvals(q).replace('p', 'q') for q in tests[f'{NO_HPP} > raw: q (BH)']],
        'Verdict': tests['label'],
    })


def supp_table_b():
    cells = pd.read_csv(OUTPUT_DIR / 'Cross_cohort_setting' / 'cells.csv')
    return pd.DataFrame({
        'Phenotype': cells.phenotype.map(NAMES), 'Metric': cells.metric.map({'PR_AUC': 'PR-AUC', 'Pearson': 'Pearson'}),
        'Trained on': cells.source, 'Tested on': '10_IL',
        'Raw': cells['raw'].round(3), 'Paper encoder': cells[PAPER].round(3), 'Encoder without 10_IL': cells[NO_HPP].round(3),
        'Paper encoder / raw': cells[f'{PAPER} / raw'].round(2), 'Without 10_IL / raw': cells[f'{NO_HPP} / raw'].round(2),
    })


def main():
    for name in ('supp_table_A', 'supp_table_B'):
        if (OUTPUT_DIR / f'{name}.csv').exists():
            raise FileExistsError(f'{OUTPUT_DIR / name}.csv already exists, not overwriting')
    tests = load_tests()
    dotplot(tests)
    pd.set_option('display.width', 250)
    for name, table in [('supp_table_A', supp_table_a(tests)), ('supp_table_B', supp_table_b())]:
        table.to_csv(OUTPUT_DIR / f'{name}.csv', index=False)
        table.to_excel(OUTPUT_DIR / f'{name}.xlsx', index=False)
        print(table.to_string(index=False), '\n')


if __name__ == '__main__':
    main()
