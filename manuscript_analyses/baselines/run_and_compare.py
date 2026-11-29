"""
The baseline representations in the paper's three analyses, and their comparison with the 30% masked autoencoder:
a separate analysis with its own tables, figures and FDR correction; the main tables are not changed.

run - the four baselines with the same splits, seeds and LightGBM settings as the paper's analyses
      (predict_phen_regression_kfold.py and cross_cohort_prediction.py). Raw and the 30% masked
      autoencoder come from the Tables 1-2 and cross-cohort runs (compare checks the splits).
        table1 - Table 1 setting (all 10_IL participants, 4 x 5-fold CV)        -> BASELINES_DIR/Table1_setting/
        table2 - Table 2 setting (100 training / 100 test, 100 repetitions)     -> BASELINES_DIR/Table2_setting/
        cross  - cross-cohort setting (train on one cohort, test on the others) -> BASELINES_DIR/Cross_cohort_setting/
      All phenotypes of each analysis.
compare - mask-AE(30%) vs each baseline. For Tables 1-2 it first checks that every split of the baseline run tested
      exactly the participants of the same split in the main run (saved test predictions).
      Test: TWO-sided (a baseline may be better); Benjamini-Hochberg FDR over phenotypes x baselines, within each analysis:
        - table1 / table2: paired Wilcoxon on the per-split differences, as Tables 1-2
        - cross: sign test over the 12 cohort pairs (in how many pairs mask-AE(30%) beats the baseline), as the
          cross-cohort figure
      Raw and mask-AE(30%) are shown for reference; mask-AE(30%) vs raw is not tested again (it is in the main analyses).
      Metrics: Pearson (continuous phenotypes), PR-AUC (binary).
      Outputs, in manuscript_outputs.BASELINES_DIR/<Table1_setting | Table2_setting | Cross_cohort_setting>/:
        - comparison.csv: one row per phenotype and baseline (means, difference, p, q)
        - table1 / table2: summary_vs_mask-AE30.{csv,xlsx}, in the format of Tables 1-2 (per phenotype: mean (std);
          mean paired difference vs mask-AE(30%); q vs mask-AE(30%))
        - cross: the dot plots (ratios to raw; each q-value labelled "<baseline> vs mask-AE(30%)") and the heatmaps
          of absolute performance, landscape and portrait, PNG and TIFF

Usage, from the repository root (compare: after run and the main runs):
    python -m LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.Baselines.run_and_compare run|compare table1|table2|cross
"""
import sys

import pandas as pd
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.multitest import multipletests

from LabData.DataAnalyses.MicrobiomeModelling.utils import round_pvals
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction import manuscript_outputs
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.Baselines import common
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.Baselines.vanilla_ae import MODEL_NAME as VANILLA_AE_MODEL
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.DonwstreamTasks import \
    predict_phen_regression_kfold as kfold, cross_cohort_prediction as cross

BASELINES = {
    'PCA': common.OUTPUT_DIR.joinpath('PCA_var99.csv'),
    'vanilla AE': common.OUTPUT_DIR.joinpath(f'{VANILLA_AE_MODEL}__embInputPlus2.csv'),
    'CLR': common.OUTPUT_DIR.joinpath('CLR.csv'),
    'MGM': common.OUTPUT_DIR.joinpath('MGM_meanpool.csv'),
}
# analysis: (setting of predict_phen_regression_kfold, or None for the cross-cohort analysis; experiment name; queue job name)
ANALYSES = {
    'table1': ('full', 'Table1_setting', 'kfBL1'),
    'table2': ('n100', 'Table2_setting', 'kfBL2'),
    'cross': (None, 'Cross_cohort_setting', 'xBasel'),
}
OURS = 'mask-AE(30%)'
COLUMNS = ['raw', OURS, *BASELINES]   # order of the table columns and figure panels
PAIR_KEYS = ['source_study', 'source_country', 'target_study', 'target_country']


# ---------------------------------------------------------------- run

def baseline_config(analysis):
    setting, experiment, jobname = ANALYSES[analysis]
    for label, path in BASELINES.items():
        assert path.exists(), f'missing representation for {label}: {path}'
    if setting is None:
        config = cross.CrossCohortConfig(experiment_name=experiment, results_root=manuscript_outputs.BASELINES_DIR)
    else:
        config = kfold.Config(setting, experiment_name=experiment, results_root=manuscript_outputs.BASELINES_DIR)
    config.representation_paths = dict(BASELINES)
    config.queue_jobname = jobname
    return config


def run(analysis):
    config = baseline_config(analysis)
    if analysis == 'cross':
        cross.submit_as_queue_job(config)   # the whole cross-cohort loop as one queue job
    else:
        kfold.run_experiment(config)        # one queue job per (phenotype, split, baseline)


# ---------------------------------------------------------------- compare

def metric_of(phenotype):
    return 'PR_AUC' if phenotype == 'gender' or phenotype.startswith('is_') else 'Pearson'


def participants(predictions):
    """(phenotype, repeat, fold) -> the set of participants tested in that split."""
    return predictions.groupby(['phenotype', 'repeat', 'fold'])['SampleName'].apply(frozenset)


def check_same_splits(baseline_dir, main_dir):
    """Every baseline was tested in every split of the main run, on exactly the same participants as raw."""
    baseline = pd.read_csv(baseline_dir / 'all_predictions.csv')
    main = pd.read_csv(main_dir / 'all_predictions.csv')
    reference = participants(main[main.model == 'raw'])
    for name in BASELINES:
        own = participants(baseline[baseline.model == name])
        assert set(own.index) == set(reference.index), f'{name}: not the same set of splits as the main run'
        differing = [key for key in reference.index if own[key] != reference[key]]
        assert not differing, f'{name}: {len(differing)} splits tested different participants than in the main run'


def load_results(analysis):
    """Baseline results plus the raw and mask-AE(30%) rows of the main run of the same analysis."""
    setting, _, _ = ANALYSES[analysis]
    config = baseline_config(analysis)
    if setting is None:
        main_dir = cross.CrossCohortConfig().results_dir
        name, keys = 'cross_cohort_results.csv', ['phenotype', *PAIR_KEYS]
    else:
        main_dir = kfold.Config(setting).results_dir
        check_same_splits(config.results_dir, main_dir)
        name, keys = 'all_results.csv', ['phenotype', 'repeat', 'fold']
    main = pd.read_csv(main_dir / name)
    combined = pd.concat([main[main.model.isin(['raw', OURS])], pd.read_csv(config.results_dir / name)], ignore_index=True)
    return config, combined, keys


def paired_scores(combined, keys, analysis, phenotype):
    """One row per split (or ordered cohort pair, source != target), one column per representation."""
    data = combined[combined.phenotype == phenotype]
    if analysis == 'cross':
        data = data[~data.is_source]
    scores = data.pivot(index=keys[1:], columns='model', values=metric_of(phenotype))[COLUMNS]
    assert scores.notna().all().all(), f'{phenotype}: missing scores (a failed job?): {scores.isna().sum().to_dict()}'
    return scores


def comparison(combined, keys, analysis):
    rows = []
    for phenotype in combined.phenotype.unique():
        scores = paired_scores(combined, keys, analysis, phenotype)
        for baseline in BASELINES:
            difference = scores[OURS] - scores[baseline]
            wins = int((difference > 0).sum())
            p = binomtest(wins, len(difference), 0.5).pvalue if analysis == 'cross' else wilcoxon(difference).pvalue
            rows.append({'phenotype': phenotype, 'metric': metric_of(phenotype), 'baseline': baseline, 'n': len(scores),
                         'raw': scores['raw'].mean(), OURS: scores[OURS].mean(), 'baseline mean': scores[baseline].mean(),
                         f'{OURS} - baseline': difference.mean(), f'{OURS} > baseline (of n)': wins, 'p (2-sided)': p})
    result = pd.DataFrame(rows)
    result['q'] = multipletests(result['p (2-sided)'], method='fdr_bh')[1]
    return result


def summary_table(combined, keys, analysis, result):
    """The format of Tables 1-2, with q-values against mask-AE(30%) instead of raw."""
    table = {}
    for phenotype in combined.phenotype.unique():
        scores = paired_scores(combined, keys, analysis, phenotype)
        tested = result[result.phenotype == phenotype].set_index('baseline')
        table[f'{phenotype}, mean (std)'] = {m: f'{scores[m].mean():.2f} ({scores[m].std():.2f})' for m in COLUMNS}
        table[f'{phenotype}, mean paired diff vs {OURS}'] = {b: f'{-tested.loc[b, f"{OURS} - baseline"]:+.3f}' for b in BASELINES}
        table[f'{phenotype}, q-value vs {OURS} (two-sided)'] = {
            b: round_pvals(tested.loc[b, 'q']).replace('p=', 'q=').replace('p<', 'q<') for b in BASELINES}
    return pd.DataFrame(table).T.reindex(columns=COLUMNS).fillna('')


def figures(config, combined):
    """Cross-cohort figure and heatmaps with the paper's own plotting functions, ours as the reference."""
    config.representation_paths = {m: None for m in COLUMNS}   # the plotting functions read only the names (panel order)
    config.compare_to = OURS
    for portrait in (False, True):
        cross.generate_models_vs_raw_dotplots(combined, config, portrait=portrait)
        cross.generate_model_heatmaps(combined, config, portrait=portrait)


def compare(analysis):
    config, combined, keys = load_results(analysis)
    result = comparison(combined, keys, analysis)
    out = config.results_dir
    if (out / 'comparison.csv').exists():
        raise FileExistsError(f"{out / 'comparison.csv'} already exists, not overwriting")
    result.to_csv(out / 'comparison.csv', index=False)
    if analysis == 'cross':
        figures(config, combined)
    else:
        table = summary_table(combined, keys, analysis, result)
        table.to_csv(out / 'summary_vs_mask-AE30.csv')
        table.to_excel(out / 'summary_vs_mask-AE30.xlsx')
    pd.set_option('display.width', 250)
    print(result.round(4).to_string(index=False))


if __name__ == '__main__':
    step, analysis = sys.argv[1], sys.argv[2]
    {'run': run, 'compare': compare}[step](analysis)
