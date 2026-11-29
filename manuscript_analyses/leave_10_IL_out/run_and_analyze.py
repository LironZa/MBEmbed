"""
Pretraining without 10_IL ('HPP' in code and file names): the paper's results with the 30% masked autoencoder
trained without 10_IL. Only that encoder is run; raw and the paper's 30% encoder come from the Tables 1-2 and
cross-cohort runs (they were run on the same splits).

tables - the results claimed in Tables 1-2: Table 1 - age, VAT mass; Table 2 - age, BMI, VAT mass, PPI use.
  - the same splits and random draws as Tables 1-2, the same LightGBM settings (predict_phen_regression_kfold.py)
  - the paper's test: one-sided paired Wilcoxon over splits against raw; Benjamini-Hochberg over the claimed results
    of each table (in Tables 1-2 themselves it is over all phenotypes x models)
  - each result labelled confirmed (q < 0.05) | same direction, not confirmed | not replicated
  - analyze first checks that every split tested the same participants as in Tables 1-2 (from the saved test predictions)
  Output: manuscript_outputs.LEAVE_HPP_OUT_DIR/<Table1_setting | Table2_setting>/ - all_results.csv, all_predictions.csv,
          config.txt, tests.csv (input of figure_and_supp_tables.py)
cross - the cross-cohort pairs with 10_IL as the test cohort. Descriptive (three pairs are too few for the sign test).
  - sources: 32_NE, 1000_IL, 1000_US; target: all 10_IL participants with age, sex and BMI. Pairs with 10_IL as the
    source are not run: their targets were seen by both encoders.
  - training exactly as in the cross-cohort analysis (cross_cohort_prediction.py): complete cases for
    age, sex and BMI; 85/15 split of the source (seed 42); LightGBM 2000 trees, early stopping (50) on the source's 15%.
  - analyze: per phenotype and source, the 10_IL scores of raw, the paper encoder and the encoder without 10_IL, and both
    encoders' ratios to raw.
  Output: manuscript_outputs.LEAVE_HPP_OUT_DIR/Cross_cohort_setting/ - cross_cohort_results.csv, config.txt, cells.csv
          (input of figure_and_supp_tables.py; cohorts labelled as in the manuscript)

run trains and tests the encoder without 10_IL (queue jobs), then analyzes; analyze only analyzes.

Usage, from the repository root (after the Tables 1-2 and cross-cohort runs):
    python -m LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.LeaveHPPOut.run_and_analyze run|analyze tables|cross
"""
import os
import sys

import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import train_test_split
from statsmodels.stats.multitest import multipletests

from LabData import config_global
from LabUtils.addloglevels import sethandlers
from LabData.DataAnalyses.MicrobiomeModelling.utils import run_environment_info
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction import manuscript_outputs
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.DonwstreamTasks import \
    predict_phen_regression_kfold as kfold, cross_cohort_prediction as cross
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.LeaveHPPOut.train_and_embed import \
    MODEL_NAME as NO_HPP_MODEL

PAPER, NO_HPP = 'mask-AE(30%)', 'mask-AE(30%, no HPP)'
NO_HPP_EMBEDDINGS = manuscript_outputs.BASE_DIR.joinpath('Representations', '10K_D2_LLD_2024', f'{NO_HPP_MODEL}__embInputPlus2.csv')
# setting of predict_phen_regression_kfold: (experiment name, claimed phenotypes, queue job name)
TABLES = {
    'full': ('Table1_setting', ['age', 'total_scan_vat_mass'], 'kfLH1'),
    'n100': ('Table2_setting', ['age', 'bmi', 'total_scan_vat_mass', 'is_PPI'], 'kfLH2'),
}
SOURCES = [(32, 'NE'), (1000, 'IL'), (1000, 'US')]
TARGET = (10, 'IL')
METRIC = {'age': 'Pearson', 'bmi': 'Pearson', 'gender': 'PR_AUC'}


# ---------------------------------------------------------------- tables: the claimed results of Tables 1-2

def tables_config(setting):
    experiment, phenotypes, jobname = TABLES[setting]
    config = kfold.Config(setting, experiment_name=experiment, results_root=manuscript_outputs.LEAVE_HPP_OUT_DIR)
    config.representation_paths = {NO_HPP: NO_HPP_EMBEDDINGS}
    config.phenotypes = phenotypes
    config.queue_jobname = jobname
    return config


def test_participants(predictions):
    """(phenotype, repeat, fold) -> the set of participants tested in that split."""
    return predictions.groupby(['phenotype', 'repeat', 'fold'])['SampleName'].apply(frozenset)


def analyze_tables(setting):
    config = tables_config(setting)
    main = kfold.Config(setting)   # the Tables 1-2 run of this setting

    # same splits: every split of this run tested exactly the participants of the same split in Tables 1-2
    own_splits = test_participants(pd.read_csv(config.results_dir / 'all_predictions.csv'))
    main_predictions = pd.read_csv(main.results_dir / 'all_predictions.csv')
    main_splits = test_participants(main_predictions[main_predictions.model == 'raw'])
    main_splits = main_splits[main_splits.index.get_level_values('phenotype').isin(config.phenotypes)]
    assert set(own_splits.index) == set(main_splits.index), 'not the same set of splits as Tables 1-2'
    differing = [key for key in main_splits.index if own_splits[key] != main_splits[key]]
    assert not differing, f'{len(differing)} splits tested different participants than in Tables 1-2'

    results = pd.concat([pd.read_csv(main.results_dir / 'all_results.csv').query('model in ["raw", @PAPER]'),
                         pd.read_csv(config.results_dir / 'all_results.csv')])
    rows = []
    for phenotype in config.phenotypes:
        metric = 'PR_AUC' if phenotype.startswith('is_') or phenotype == 'gender' else 'Pearson'
        cells = results[results.phenotype == phenotype].pivot(index=['repeat', 'fold'], columns='model', values=metric)
        cells = cells[['raw', PAPER, NO_HPP]]
        assert cells.notna().all().all(), f'{phenotype}: missing scores (a failed job?): {cells.isna().sum().to_dict()}'
        difference = cells[NO_HPP] - cells['raw']
        rows.append({'phenotype': phenotype, 'metric': metric, 'splits': len(cells),
                     'raw: mean': cells['raw'].mean(), 'raw: SD': cells['raw'].std(),
                     f'{PAPER}: mean': cells[PAPER].mean(), f'{PAPER}: SD': cells[PAPER].std(),
                     f'{NO_HPP}: mean': cells[NO_HPP].mean(), f'{NO_HPP}: SD': cells[NO_HPP].std(),
                     f'{PAPER} - raw': (cells[PAPER] - cells['raw']).mean(),
                     f'{NO_HPP} - raw': difference.mean(), f'{NO_HPP} > raw (splits)': int((difference > 0).sum()),
                     f'{NO_HPP} > raw: p': wilcoxon(difference, alternative='greater').pvalue})
    tests = pd.DataFrame(rows)
    # Benjamini-Hochberg over the claimed results of this table (Tables 1-2: over all phenotypes x models)
    tests[f'{NO_HPP} > raw: q (BH)'] = multipletests(tests[f'{NO_HPP} > raw: p'], method='fdr_bh')[1]
    tests['label'] = ['confirmed' if q < 0.05 else ('same direction, not confirmed' if d > 0 else 'not replicated')
                      for q, d in zip(tests[f'{NO_HPP} > raw: q (BH)'], tests[f'{NO_HPP} - raw'])]
    tests.to_csv(config.results_dir / 'tests.csv', index=False)
    pd.set_option('display.width', 250)
    print(tests.round(4).to_string(index=False))


# ---------------------------------------------------------------- cross: the cross-cohort pairs into 10_IL

def cross_config():
    config = cross.CrossCohortConfig(experiment_name='Cross_cohort_setting', results_root=manuscript_outputs.LEAVE_HPP_OUT_DIR)
    config.representation_paths = {NO_HPP: NO_HPP_EMBEDDINGS}
    return config


def train_on_sources_test_on_hpp(config):
    """Runs on a compute node: as the cross-cohort analysis, restricted to the three sources and the target HPP."""
    metadata = pd.read_csv(config.metadata_file, index_col='SampleName', low_memory=False)
    metadata = metadata.loc[metadata[config.phenotypes].dropna().index]   # complete cases in all three phenotypes
    X = pd.read_csv(NO_HPP_EMBEDDINGS, index_col=0)
    rows = []
    for phenotype in config.phenotypes:
        for source in SOURCES:
            source_data = cross.get_cohort_data(metadata, *source)
            train_samples, test_samples = train_test_split(source_data.index, test_size=config.test_frac,
                                                           random_state=config.random_seed)
            trained_model, source_metrics = cross.process_experiment(NO_HPP, NO_HPP_EMBEDDINGS, source_data, train_samples,
                                                                     test_samples, phenotype, source, config)
            target_y = cross.get_cohort_data(metadata, *TARGET)[phenotype]
            common = X.index.intersection(target_y.index)
            metrics = cross.evaluate_predictions(target_y.loc[common], trained_model.predict(X.loc[common]), phenotype == 'gender')
            rows.append({'model': NO_HPP, 'phenotype': phenotype, 'source_study': source[0], 'source_country': source[1],
                         'target_study': TARGET[0], 'target_country': TARGET[1], 'is_source': False,
                         'n_train': len(train_samples), 'n_target': len(common), **metrics})
    pd.DataFrame(rows).to_csv(config.results_dir / 'cross_cohort_results.csv', index=False)


def run_cross():
    config = cross_config()
    if (config.results_dir / 'cross_cohort_results.csv').exists():
        raise FileExistsError(f"{config.results_dir / 'cross_cohort_results.csv'} already exists, not overwriting")
    with open(config.results_dir / 'config.txt', 'w') as f:
        for key, value in {**config.__dict__, **run_environment_info(),
                           **manuscript_outputs.input_checksums([config.metadata_file, NO_HPP_EMBEDDINGS])}.items():
            f.write(f'{key}: {value}\n')
    sethandlers(file_dir=config_global.log_dir)
    os.chdir(manuscript_outputs.JOBS_DIR)
    with config_global.qp(jobname='xLHO', q=['himem8.q', 'himem7.q'], _trds_def=10, _mem_def='40G', _tryrerun=False) as q:
        q.startpermanentrun()
        q.wait([q.method(train_on_sources_test_on_hpp, (config,))])


def analyze_cross():
    config = cross_config()
    main = cross.CrossCohortConfig()   # the cross-cohort run (all representations)
    results = pd.concat([pd.read_csv(main.results_dir / 'cross_cohort_results.csv').query('model in ["raw", @PAPER]'),
                         pd.read_csv(config.results_dir / 'cross_cohort_results.csv')])
    results = results[(~results.is_source) & (results.target_study == TARGET[0]) & (results.target_country == TARGET[1])]
    results['source'] = results.source_study.astype(str) + '_' + results.source_country
    rows = []
    for phenotype in config.phenotypes:
        for source in [f'{s}_{c}' for s, c in SOURCES]:
            score = results[(results.phenotype == phenotype) & (results.source == source)].set_index('model')[METRIC[phenotype]]
            rows.append({'phenotype': phenotype, 'metric': METRIC[phenotype], 'source': source,
                         'raw': score['raw'], PAPER: score[PAPER], NO_HPP: score[NO_HPP],
                         f'{PAPER} / raw': score[PAPER] / score['raw'], f'{NO_HPP} / raw': score[NO_HPP] / score['raw']})
    cells = pd.DataFrame(rows)
    cells.to_csv(config.results_dir / 'cells.csv', index=False)
    pd.set_option('display.width', 250)
    print(cells.round(3).to_string(index=False))


if __name__ == '__main__':
    step, analysis = sys.argv[1], sys.argv[2]
    if analysis == 'tables':
        for setting in TABLES:
            if step == 'run':
                kfold.run_experiment(tables_config(setting))   # one queue job per (phenotype, split)
            analyze_tables(setting)
    elif analysis == 'cross':
        if step == 'run':
            run_cross()
        analyze_cross()
    else:
        raise ValueError(f'unknown analysis {analysis!r}: tables or cross')
