"""
Predicting phenotypes from raw species abundances or from the representations (Tables 1-2).
Config('full'): Table 1, all participants, 4 x 5-fold cross-validation.
Config('n100'): Table 2, 100 training and 100 test participants, 100 repetitions.
"""
import os
import pickle
import random
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.metrics import precision_recall_curve, auc
from scipy.stats import pearsonr, wilcoxon, false_discovery_control, t as t_distribution

from LabData.DataAnalyses.MicrobiomeModelling.utils import subsample_dataset, round_pvals, run_environment_info
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction import manuscript_outputs
from LabData import config_global
from LabUtils.addloglevels import sethandlers

SCGPT_REPRESENTATIONS = Path('scGPT', 'new_emb.csv')   # scGPT sample embeddings (pretraining/scgpt_train_and_embed.py); lab-internal directory not shown
JOBS_DIR = manuscript_outputs.JOBS_DIR   # working folder of the cluster queue jobs (their logs)


class Config:
    def __init__(self, setting: str = 'n100', experiment_name: Optional[str] = None, results_root: Optional[Path] = None):
        """setting: 'full' (Table 1) or 'n100' (Table 2); sets the values below that depend on it.
        experiment_name: output sub-folder (default: Table1_full_cohort / Table2_n100).
        results_root: where the sub-folder is made (default: manuscript_outputs.TABLES_1_2_DIR)."""
        assert setting in ('full', 'n100'), "setting must be 'full' or 'n100'"
        self.setting = setting
        base_dir = Path(config_global.analyses_base_dir).joinpath('10K_MicrobiomeModelling')

        # Input files
        self.metadata_file = base_dir.joinpath('DATA', '10K_bf500_ex_feats_full_mb_metadata.csv')
        self.representation_paths = {
            'raw': base_dir.joinpath('DATA', '10K_bf500_full_mb.csv'),
            'scVI': base_dir.joinpath('scVI', 'exp4_context_bf500_gene-batch', 'scvi_representations.csv'),
            'scGPT': SCGPT_REPRESENTATIONS,
            'mask-AE(10%)': base_dir.joinpath('Representations', '10K_D2_LLD_2024', '10K_D2_Lifeline_deep_bf500_90d_min0001_'
                                                                                 'log10UnNormed_Plus2_dim1024_lr0.0005_bs256_e350_MSE_DO10'
                                                                                 '_1Ls_mish_BN_lossMasked_mask_mf10_mv-2_NM__embInputPlus2.csv'),
            'mask-AE(30%)': base_dir.joinpath('Representations', '10K_D2_LLD_2024', "10K_D2_Lifeline_deep_bf500_90d_min0001_"
                                                                                  "log10UnNormed_Plus2_dim1024_lr0.0005_bs256_e350_MSE_DO25"
                                                                                  "_1Ls_GELU_BN_lossMasked_mask_mf30_mv-2_NM__embInputPlus2.csv"),
            'mask-AE(70%)': base_dir.joinpath('Representations', '10K_D2_LLD_2024', 'J_10K_D2_Lifeline_deep_bf500_90d_min0001_'
                                                                                  'log10UnNormed_Plus2_dim1024_lr0.0005_bs512_e300_MSE_DO10'
                                                                                  '_1Ls_mish_BN_lossMasked_mask_mf70_mv-2_NM__embInputPlus2.csv'),
            'mask-transformer(30%)- max': base_dir.joinpath('Representations', '10K_D2_LLD_2024', '10K_D2_Lifeline_deep_bf500_log10_'
                                                                                                 'dim256_bins10Squantiles_tr_reg_lr0.001_bs256_'
                                                                                                 'e100_MSE_DO10_Ls2_nH16_lossOnMasked_FF512_mf30_'
                                                                                                 'epoch260_max_pooling.csv'),
            'mask-transformer(30%)- mean': base_dir.joinpath('Representations', '10K_D2_LLD_2024', '10K_D2_Lifeline_deep_bf500_log10_'
                                                                                                 'dim256_bins10Squantiles_tr_reg_lr0.001_bs256_'
                                                                                                 'e100_MSE_DO10_Ls2_nH16_lossOnMasked_FF512_mf30_'
                                                                                                 'epoch260_mean_pooling.csv'),
            'mask-transformer(30%)- mean & max': base_dir.joinpath('Representations', '10K_D2_LLD_2024', '10K_D2_Lifeline_deep_bf500_log10_'
                                                                                                 'dim256_bins10Squantiles_tr_reg_lr0.001_bs256_'
                                                                                                 'e100_MSE_DO10_Ls2_nH16_lossOnMasked_FF512_mf30_'
                                                                                                 'epoch260_mean_and_max_pooling.csv'),
        }

        # Experiment setup
        self.experiment_name = {'full': 'Table1_full_cohort', 'n100': 'Table2_n100'}[setting]
        if experiment_name is not None:
            self.experiment_name = experiment_name
        results_root = manuscript_outputs.TABLES_1_2_DIR if results_root is None else Path(results_root)
        self.results_dir = results_root.joinpath(self.experiment_name)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # Table 2: train and test sets of subsample_size participants, n_repeats times; Table 1: n_repeats x k-fold CV
        self.subsample_size = None if setting == 'full' else 100
        if setting == 'full':
            self.test_frac = .15   # share of each training fold used for early stopping
            self.n_folds = 5
        self.n_repeats = 4 if self.subsample_size is None else 100
        self.random_seed = 42
        # Queue job name (max 6 characters are kept); concurrent runs need different job names
        self.queue_jobname = {'full': 'kfT1', 'n100': 'kfT2'}[setting]
        self.queue_names = ['himem8.q', 'himem7.q']
        self.phenotypes = ['age', 'gender', 'bmi', 'total_scan_vat_mass', 'is_PPI',
                           'is_Hyperlipidemia', 'is_Fatty Liver Disease']
        self.plot_binary_metrics = ['PR_AUC']   # metric of the binary phenotypes in the summary tables

        # Model settings
        self.lgbm_params = {
            'learning_rate': 0.001,
            'n_estimators': 2000 if self.subsample_size is None else 1000,
            'max_depth': 3,
            'min_child_samples': 30,
            'subsample': 0.7,
            'subsample_freq': 1,
            'colsample_bytree': 0.6,
            'verbosity': -1,
            'seed': self.random_seed,
        }
        if setting == 'full':
            self.lgbm_params['early_stopping_rounds'] = 80


def set_random_seed(seed: int):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                         is_binary: bool) -> Dict[str, float]:
    """PR-AUC for binary phenotypes, Pearson r for continuous ones"""
    if is_binary:
        precision, recall, _ = precision_recall_curve(y_true, y_pred)
        return {'PR_AUC': auc(recall, precision)}
    else:
        pearson_corr, _ = pearsonr(y_true, y_pred)
        return {'Pearson': pearson_corr}


def train_evaluate_model(X_train: np.ndarray, X_val: Optional[np.ndarray], X_test: np.ndarray,
                        y_train: np.ndarray, y_val: Optional[np.ndarray], y_test: np.ndarray,
                        is_binary: bool, config: Config):
    """Train a LightGBM model and evaluate it on the test set. Returns (metrics, test predictions)."""
    params = config.lgbm_params.copy()
    n_estimators = params.pop('n_estimators')
    params.update({
        'objective': 'binary' if is_binary else 'regression',
        'metric': 'auc' if is_binary else 'rmse',
    })
    if is_binary:   # class weighting: negatives / positives
        params['scale_pos_weight'] = (1 - y_train).sum() / y_train.sum()

    train_data = lgb.Dataset(X_train, label=y_train)

    # Only use validation set if early stopping is enabled and validation data is provided
    if ('early_stopping_rounds' in params and params['early_stopping_rounds'] is not None) and (X_val is not None and y_val is not None):
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        model = lgb.train(params, train_data, num_boost_round=n_estimators, valid_sets=[val_data])
    else:
        model = lgb.train(params, train_data, num_boost_round=n_estimators)

    y_pred = model.predict(X_test)

    metrics = evaluate_predictions(y_test, y_pred, is_binary)
    return metrics, y_pred


def model_vs_raw_pvalue(differences: pd.Series) -> float:
    """One-sided Wilcoxon signed-rank test that the model performs better than raw.
    differences: model minus raw, one value per split (both were trained and tested on identical splits)."""
    return wilcoxon(differences, alternative='greater').pvalue


def mean_difference_ci(differences: pd.Series, level: float = 0.95):
    """t-interval for the mean of the per-split differences."""
    n = len(differences)
    half_width = t_distribution.ppf(0.5 + level / 2, n - 1) * differences.std() / np.sqrt(n)
    return differences.mean() - half_width, differences.mean() + half_width


def generate_summary_tables(results_df: pd.DataFrame, config: Config):
    """Generate summary tables for each binary metric with statistical comparison to raw model"""
    test_tag = '_wilcoxonPaired'
    binary_metrics = config.plot_binary_metrics

    for binary_metric in binary_metrics:
        # Create dict to store row data
        rows_dict = {}

        # Get list of models
        models = list(config.representation_paths.keys())

        # Collect all p-values for correction
        all_pvalues = []
        pvalue_info = []  # Store (phenotype, model) pairs for tracking

        # Process each phenotype as rows
        for phenotype in config.phenotypes:
            # Create row keys for this phenotype
            mean_std_key = f"{phenotype}, mean (std)"
            n_key = f"{phenotype}, N"
            diff_key = f"{phenotype}, mean paired diff vs raw" + (" [95% CI]" if config.subsample_size else "")
            pval_key = f"{phenotype}, p-value"

            # Initialize empty dictionaries for each row
            rows_dict[mean_std_key] = {}
            rows_dict[n_key] = {}
            rows_dict[diff_key] = {}
            rows_dict[pval_key] = {}

            # One row per split (repeat, fold), one column per model: since all models were run on the same
            # splits, this aligns each model's value with raw's value on the identical split.
            is_binary = phenotype.startswith('is_') or phenotype == 'gender'
            metric = binary_metric if is_binary else 'Pearson'
            per_split = results_df[results_df['phenotype'] == phenotype].pivot(
                index=['repeat', 'fold'], columns='model', values=metric)

            # Fill in data for each model (columns)
            for model in models:
                is_binary = phenotype.startswith('is_') or phenotype == 'gender'
                metric = binary_metric if is_binary else 'Pearson'

                # Get performance data
                phenotype_data = results_df[
                    (results_df['model'] == model) &
                    (results_df['phenotype'] == phenotype)
                    ][metric]

                # Calculate mean and std
                mean = phenotype_data.mean()
                std = phenotype_data.std()

                # Store as phenotype rows with model columns
                rows_dict[mean_std_key][model] = f"{mean:.2f} ({std:.2f})"
                rows_dict[n_key][model] = len(phenotype_data)

                # Statistical comparison logic
                if model != 'raw':
                    differences = (per_split[model] - per_split['raw']).dropna()  # paired, one per split
                    rows_dict[diff_key][model] = f"{differences.mean():+.3f}"
                    if config.subsample_size:
                        # Table 2: 95% confidence interval of the mean paired difference, a t-interval over the
                        # repetitions (each repetition draws new participants)
                        low, high = mean_difference_ci(differences)
                        rows_dict[diff_key][model] += f" [{low:+.3f}, {high:+.3f}]"
                    try:
                        p_value = model_vs_raw_pvalue(differences)
                        rows_dict[pval_key][model] = round_pvals(p_value, p_thresh=None)
                        # Collect p-values for correction
                        all_pvalues.append(p_value)
                        pvalue_info.append((phenotype, model))
                    except Exception:
                        rows_dict[pval_key][model] = "N/A"
                        all_pvalues.append(np.nan)
                        pvalue_info.append((phenotype, model))
                else:
                    rows_dict[pval_key][model] = ""
                    rows_dict[diff_key][model] = ""

        # Create DataFrame with phenotypes as rows
        summary_df = pd.DataFrame(rows_dict).T

        # Save original version
        summary_df.to_csv(config.results_dir / f'summary_{binary_metric}_Pearson{test_tag}_all.csv', index=True)
        summary_df.to_excel(config.results_dir / f'summary_{binary_metric}_Pearson{test_tag}_all.xlsx')

        # Apply the multiple testing correction

        def apply_correction_and_save(summary_df, valid_pvalues, pvalue_info, all_pvalues,
                                      correction_func, correction_name, config, binary_metric):
            """Helper function to apply correction and save results"""
            corrected_pvals = correction_func(valid_pvalues)

            # Create corrected version, excluding N rows
            summary_df_corrected = summary_df[~summary_df.index.str.contains(', N')].copy()

            # Rename index from p-value to q-value
            summary_df_corrected.index = summary_df_corrected.index.str.replace(', p-value', ', q-value')

            # Update q-values with corrections
            valid_idx = 0
            for i, (phenotype, model) in enumerate(pvalue_info):
                if not np.isnan(all_pvalues[i]):
                    qval_key = f"{phenotype}, q-value"
                    corrected_text = round_pvals(corrected_pvals[valid_idx], p_thresh=None).replace('p=', 'q=').replace('p<', 'q<').replace('q=1', 'n.s.')
                    summary_df_corrected.loc[qval_key, model] = corrected_text
                    valid_idx += 1

            # Save corrected version
            summary_df_corrected.to_csv(config.results_dir / f'summary_{binary_metric}_Pearson{test_tag}_{correction_name}_all.csv', index=True)
            summary_df_corrected.to_excel(config.results_dir / f'summary_{binary_metric}_Pearson{test_tag}_{correction_name}_all.xlsx')

        valid_pvalues = [p for p in all_pvalues if not np.isnan(p)]
        if len(valid_pvalues) > 0:
            # Benjamini-Hochberg over all phenotypes x models
            fdr_correction = lambda pvals: false_discovery_control(pvals, method='bh')
            apply_correction_and_save(summary_df, valid_pvalues, pvalue_info, all_pvalues,
                                      fdr_correction, 'fdr', config, binary_metric)



def process_experiment(model_name: str, rep_path: Path, y: pd.Series,
                      train_samples: np.ndarray, val_samples: Optional[np.ndarray],
                      test_samples: np.ndarray,
                      phenotype: str, repeat: int, fold_idx: int,
                      config: Config, result_path: Path) -> None:
    """Process a single experiment"""
    # Load data
    X = pd.read_csv(rep_path, index_col=0)

    # Use only samples available in this representation
    available_samples = X.index.intersection(y.index)
    X = X.loc[available_samples]
    y = y.loc[available_samples]

    # Use sample IDs to split
    X_train = X.loc[np.intersect1d(train_samples, available_samples)]
    X_test = X.loc[np.intersect1d(test_samples, available_samples)]
    y_train = y.loc[X_train.index]
    y_test = y.loc[X_test.index]

    if val_samples is not None:
        X_val = X.loc[np.intersect1d(val_samples, available_samples)]
        y_val = y.loc[X_val.index]
    else:
        X_val = None
        y_val = None


    # binary?
    is_binary = phenotype.startswith('is_') or phenotype == 'gender'

    # train
    metrics, y_pred = train_evaluate_model(X_train, X_val, X_test,
                                           y_train, y_val, y_test,
                                           is_binary, config)
    # Test-set predictions, one row per test sample of this split (merged into all_predictions.csv, which records
    # which participants were tested in every split); file name mirrors the temp result's name
    predictions = pd.DataFrame({'model': model_name, 'phenotype': phenotype, 'repeat': repeat, 'fold': fold_idx,
                                'SampleName': X_test.index, 'y_true': y_test.values, 'y_pred': y_pred})
    predictions.to_csv(result_path.with_name(result_path.name.replace('temp_result_', 'temp_pred_'))
                       .with_suffix('.csv'), index=False)
    print(f"{model_name}, {phenotype}, {metrics}")
    print(f"train: {len(X_train)}, test: {len(X_test)}")
    result = {
        'model': model_name,
        'phenotype': phenotype,
        'repeat': repeat,
        'fold': fold_idx,
        **metrics
    }
    with open(result_path, 'wb') as f:
        pickle.dump(result, f)
    return


def merge_results(config: Config) -> pd.DataFrame:
    """Merge all individual result files into a DataFrame and clean up"""
    all_results = []

    # Load all result files
    for result_file in config.results_dir.glob('temp_result_*.pkl'):
        with open(result_file, 'rb') as f:
            result = pickle.load(f)
            all_results.append(result)
        # Delete individual result file
        result_file.unlink()

    return pd.DataFrame(all_results)


_handlers_set = False


def run_experiment(config: Config):
    """Main experiment runner"""
    # Never overwrite a finished experiment
    if (config.results_dir / 'all_results.csv').exists():
        raise FileExistsError(f"{config.results_dir / 'all_results.csv'} already exists; use a new experiment_name")
    # Leftover per-job files of an interrupted run would be merged into this run's results
    leftovers = list(config.results_dir.glob('temp_result_*.pkl')) + list(config.results_dir.glob('temp_pred_*.csv'))
    if leftovers:
        raise FileExistsError(f"{len(leftovers)} temp_* files from an earlier, unfinished run are in {config.results_dir}; remove them first")

    set_random_seed(config.random_seed)

    # Save config
    with open(config.results_dir / 'config.txt', 'w') as f:
        for key, value in config.__dict__.items():
            f.write(f"{key}: {value}\n")
        for key, value in run_environment_info().items():
            f.write(f"{key}: {value}\n")
        # Checksums of the input files, so that the inputs of this run can be verified later
        for path, checksum in manuscript_outputs.input_checksums([config.metadata_file, *config.representation_paths.values()]).items():
            f.write(f"sha256 {path}: {checksum}\n")

    # Load metadata
    metadata = pd.read_csv(config.metadata_file, index_col='SampleName', low_memory=False)

    global _handlers_set
    if not _handlers_set:   # LabUtils allows setting the log handlers only once per process
        sethandlers(file_dir=config_global.log_dir)
        _handlers_set = True
    os.chdir(JOBS_DIR)
    queue = config_global.qp(jobname=config.queue_jobname, q=config.queue_names, _trds_def=10,
                             _mem_def='10G', _tryrerun=False, max_r=600)
    with queue as q:

        q.startpermanentrun()
        waiton = []

        for phenotype in config.phenotypes:
            y = metadata[phenotype].dropna()
            is_binary = phenotype.startswith('is_') or phenotype == 'gender'

            for repeat in range(config.n_repeats):

                # Table 2: subsampled train and test sets, no validation set (no early stopping)
                if config.subsample_size:
                    remaining_idx = y.index
                    np.random.seed(config.random_seed + repeat)

                    # Binary phenotypes: 50% positives and 50% negatives in both train and test sets (chance PR-AUC 0.5)
                    # Sample train set
                    y_train = subsample_dataset(y, config.subsample_size, is_binary)
                    remaining_idx = remaining_idx.difference(y_train.index)

                    # Sample test set from remaining samples
                    np.random.seed(config.random_seed + repeat + 1)  # Different seed for test set
                    y_test = subsample_dataset(y.loc[remaining_idx], config.subsample_size, is_binary)

                    splits = [(y_train.index, None, y_test.index)]

                # Table 1: all participants, k-fold CV; part of each training fold is the early-stopping validation set
                else:
                    sample_ids = y.index.values
                    if is_binary:
                        kf = StratifiedKFold(n_splits=config.n_folds, shuffle=True,
                                             random_state=config.random_seed + repeat)
                        fold_splits = list(kf.split(sample_ids, y))
                    else:
                        kf = KFold(n_splits=config.n_folds, shuffle=True,
                                   random_state=config.random_seed + repeat)
                        fold_splits = list(kf.split(sample_ids))

                    splits = []
                    for test_fold_idx, (train_val_idx, test_idx) in enumerate(fold_splits):
                        train_val_samples = sample_ids[train_val_idx]
                        test_samples = sample_ids[test_idx]

                        # Split train_val into train and validation using sample IDs
                        train_samples, val_samples = train_test_split(
                            train_val_samples,
                            test_size=config.test_frac,
                            stratify=y.loc[train_val_samples] if is_binary else None,
                            random_state=config.random_seed + repeat
                        )
                        splits.append((train_samples, val_samples, test_samples))

                # Queue jobs for all splits and models
                for fold_idx, (train_samples, val_samples, test_samples) in enumerate(splits):
                    for model_name, rep_path in config.representation_paths.items():
                        result_path = config.results_dir / f'temp_result_{phenotype}_{repeat}_{fold_idx}_{model_name}.pkl'
                        waiton.append(q.method(
                            process_experiment,
                            (model_name, rep_path, y, train_samples, val_samples, test_samples,
                             phenotype, repeat, fold_idx, config, result_path)
                        ))

        q.wait(waiton)


    # Save all results and create summaries
    results_df = merge_results(config)
    print(f"Results:\n{results_df}")
    results_df.to_csv(config.results_dir / 'all_results.csv', index=False)

    prediction_files = sorted(config.results_dir.glob('temp_pred_*.csv'))
    pd.concat([pd.read_csv(f) for f in prediction_files]).to_csv(config.results_dir / 'all_predictions.csv', index=False)
    for f in prediction_files:
        f.unlink()
    return


def only_analyze_experiment(config: Config):
    """Summary tables of a finished experiment (from its all_results.csv)."""
    results_df = pd.read_csv(config.results_dir / 'all_results.csv')
    generate_summary_tables(results_df, config)
    return


if __name__ == "__main__":
    # Run both tables (Table 1 setting 'full', Table 2 setting 'n100') and make their summary tables
    for setting in ('full', 'n100'):
        config = Config(setting)
        run_experiment(config)
        only_analyze_experiment(config)
