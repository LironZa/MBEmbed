"""
Cross-cohort prediction: Fig 2 (ratio of each representation's performance to raw, sign test with FDR) and
S4 Fig (heatmaps of absolute performance).

Runs the analysis as one queue job, then makes the figures:
    python -m LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.DonwstreamTasks.cross_cohort_prediction
Output: manuscript_outputs.CROSS_COHORT_DIR/Cross_cohort_all_models/ (figures as PNG and TIFF)
"""
import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import matplotlib
matplotlib.use('Agg')  # Set non-interactive backend

from pathlib import Path
from typing import Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
import lightgbm as lgb
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, auc
from scipy.stats import pearsonr, binom, binomtest, false_discovery_control

from LabData.DataAnalyses.MicrobiomeModelling.utils import round_pvals, run_environment_info
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction import manuscript_outputs
from LabData import config_global
from LabUtils.addloglevels import sethandlers

# scGPT sample embeddings (pretraining/scgpt_train_and_embed.py); lab-internal directory not shown
SCGPT_EMBEDDINGS_PATH = Path('scGPT', 'new_emb.csv')
JOBS_DIR = manuscript_outputs.JOBS_DIR   # working folder of the cluster queue jobs (their logs)


class CrossCohortConfig:
    def __init__(self, experiment_name: Optional[str] = None, results_root: Optional[Path] = None):
        """experiment_name: name of the results sub-folder (default: Cross_cohort_all_models).
        results_root: where the sub-folder is made (default: manuscript_outputs.CROSS_COHORT_DIR)."""
        base_dir = Path(config_global.analyses_base_dir).joinpath('10K_MicrobiomeModelling')

        # Masked-AE embeddings: encoder input log10(RA) + 2 ('__embInputPlus2'; extract_representations.py).
        # Metadata: invalid 1000_IL ages set to missing (questionnaire dated 1970; 2,952 participants;
        # exclude_invalid_d2_ages.py); otherwise identical to 10K_D2_Lifeline_deep_bf500_ex_feats_full_mb_metadata.csv
        self.metadata_file = base_dir.joinpath('DATA', '10K_D2_Lifeline_deep_bf500_ex_feats_full_mb_metadata_D2invalidAgeMissing.csv')
        self.representation_paths = {
            'raw': base_dir.joinpath('DATA', '10K_D2_Lifeline_deep_bf500_full_mb.csv'),
            'scVI': base_dir.joinpath('scVI', 'exp4_context_bf500_gene-batch', 'scvi_representations.csv'),
            'scGPT': SCGPT_EMBEDDINGS_PATH,
            'mask-AE(10%)': base_dir.joinpath('Representations', '10K_D2_LLD_2024',
                '10K_D2_Lifeline_deep_bf500_90d_min0001_log10UnNormed_Plus2_dim1024_lr0.0005_bs256_e350_MSE_DO10_1Ls_mish_BN_lossMasked_mask_mf10_mv-2_NM__embInputPlus2.csv'),
            'mask-AE(30%)': base_dir.joinpath('Representations', '10K_D2_LLD_2024',
                "10K_D2_Lifeline_deep_bf500_90d_min0001_log10UnNormed_Plus2_dim1024_lr0.0005_bs256_e350_MSE_DO25_1Ls_GELU_BN_lossMasked_mask_mf30_mv-2_NM__embInputPlus2.csv"),
            'mask-AE(70%)': base_dir.joinpath('Representations', '10K_D2_LLD_2024',
                'J_10K_D2_Lifeline_deep_bf500_90d_min0001_log10UnNormed_Plus2_dim1024_lr0.0005_bs512_e300_MSE_DO10_1Ls_mish_BN_lossMasked_mask_mf70_mv-2_NM__embInputPlus2.csv'),
        }

        # Experiment setup
        self.experiment_name = 'Cross_cohort_all_models' if experiment_name is None else experiment_name
        results_root = manuscript_outputs.CROSS_COHORT_DIR if results_root is None else Path(results_root)
        self.results_dir = results_root.joinpath(self.experiment_name)
        # Test over the cross-cohort pairs. None (Fig 2): each model against raw, one-sided sign test (binomial test
        # on how many of the cohort pairs the model beats raw). A model name (baseline comparison): each other model
        # against that model, two-sided sign test on how many pairs the reference beats the model (equivalently, whose
        # ratio to raw is higher); the reference itself is plotted without a q-value.
        self.compare_to = None
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.figs_dir = self.results_dir

        # Cohorts (StudyTypeID, country); numbers: samples in the species table (before the complete-case filter)
        self.cohort_pairs = [
            (10, 'IL'),  # 11,084
            (32, 'NE'),  # 8,129
            (1000, 'IL'),  # 59,945
            (1000, 'US'),  # 6,206
        ]

        # Experiment settings
        self.test_frac = 0.15
        self.random_seed = 42
        self.phenotypes = ['age', 'gender', 'bmi']

        # Model settings
        self.lgbm_params = {
            'learning_rate': 0.001,
            'n_estimators': 2000,
            'max_depth': 3,
            'min_child_samples': 30,
            'subsample': 0.7,
            'subsample_freq': 1,
            'colsample_bytree': 0.6,
            'verbosity': -1,
            'seed': self.random_seed,
            'early_stopping_rounds': 50  # Using test set for early stopping in cross-cohort setup
        }

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                         is_binary: bool) -> Dict[str, float]:
    """PR-AUC for binary phenotypes, Pearson r for continuous ones"""
    if is_binary:
        precision, recall, _ = precision_recall_curve(y_true, y_pred)
        return {'PR_AUC': auc(recall, precision)}
    else:
        pearson_corr, _ = pearsonr(y_true, y_pred)
        return {'Pearson': pearson_corr}


def get_cohort_data(metadata: pd.DataFrame, study_id: int, country: str) -> pd.DataFrame:
    """Get data for specific cohort"""
    return metadata[
        (metadata['StudyTypeID'] == study_id) &
        (metadata['country'] == country)
        ]


def train_evaluate_model(X_train: np.ndarray, X_test: np.ndarray,
                         y_train: np.ndarray, y_test: np.ndarray,
                         is_binary: bool, config: CrossCohortConfig) -> Tuple[Any, Dict[str, float]]:
    """Train a LightGBM model and evaluate it on the source cohort's test set (also used for early stopping)"""
    params = config.lgbm_params.copy()
    n_estimators = params.pop('n_estimators')
    params.update({
        'objective': 'binary' if is_binary else 'regression',
        'metric': 'auc' if is_binary else 'rmse',
    })
    if is_binary:   # class weighting: negatives / positives
        params['scale_pos_weight'] = (1 - y_train).sum() / y_train.sum()

    train_data = lgb.Dataset(X_train, label=y_train)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

    # Use test set for early stopping in cross-cohort setup
    model = lgb.train(params, train_data, num_boost_round=n_estimators,
                      valid_sets=[test_data])
    y_pred = model.predict(X_test)

    return model, evaluate_predictions(y_test, y_pred, is_binary)


def process_experiment(model_name: str, rep_path: Path,
                       source_data: pd.DataFrame,
                       train_samples: np.ndarray, test_samples: np.ndarray,
                       phenotype: str, source_cohort: Tuple[int, str],
                       config: CrossCohortConfig) -> Tuple[Any, Dict]:
    """Train model on source cohort and return model with its performance metrics"""
    print(f"Training {model_name} on {source_cohort} for {phenotype}")

    # Load data
    X = pd.read_csv(rep_path, index_col=0)

    # Get source cohort data
    source_y = source_data[phenotype]
    common_samples = X.index.intersection(source_y.index)
    if len(common_samples) == 0:
        print(f"Warning: No common samples between source cohort {source_cohort} phen and mb data")
        return
    source_X = X.loc[common_samples]

    # Train/test split for source cohort
    train_samples_exist = train_samples.intersection(common_samples)
    test_samples_exist = test_samples.intersection(common_samples)
    X_train = source_X.loc[train_samples_exist]
    X_test = source_X.loc[test_samples_exist]
    y_train = source_y.loc[train_samples_exist]
    y_test = source_y.loc[test_samples_exist]

    is_binary = phenotype == 'gender'

    # Train and evaluate on source cohort
    trained_model, source_metrics = train_evaluate_model(
        X_train, X_test, y_train, y_test, is_binary, config
    )

    return trained_model, source_metrics


def create_performance_matrix(results_df: pd.DataFrame, model_name: str,
                              phenotype: str, bin_metric: str, cont_metric: str,
                              config: CrossCohortConfig) -> pd.DataFrame:
    # Select appropriate metric
    metric = bin_metric if phenotype == 'gender' else cont_metric

    # Filter data for this model and phenotype
    df = results_df[results_df['model'] == model_name]
    df = df[df['phenotype'] == phenotype]

    # Create cohort identifiers
    df['source'] = df['source_study'].astype(str) + '_' + df['source_country']
    df['target'] = df['target_study'].astype(str) + '_' + df['target_country']

    # Pivot to create matrix
    matrix = df.pivot(index='source', columns='target', values=metric)

    return matrix


def generate_model_heatmaps(results_df: pd.DataFrame, config: CrossCohortConfig,
                            bin_metric: str = 'PR_AUC', cont_metric: str = 'Pearson',
                            portrait: bool = False):
    """Heatmaps of the absolute performance (train cohort x test cohort), all models in one figure (S4 Fig).
    The diagonal cells (train = test cohort) are scored on the source's 15% that was also used for early stopping,
    so they are slightly optimistic; Fig 2 excludes them.

    Args:
        results_df: DataFrame with results
        config: Configuration object
        bin_metric: Metric to use for binary phenotypes
        cont_metric: Metric to use for continuous phenotypes
        portrait: If True, phenotypes as columns and models as rows
    """

    tfs = 14
    models = list(config.representation_paths.keys())
    phenotypes = config.phenotypes

    # Determine layout based on portrait flag
    if portrait:
        # Phenotypes as columns, models as rows
        nrows, ncols = len(models), len(phenotypes)
        figsize = (len(phenotypes) * 3, len(models) * 3)
    else:
        # Phenotypes as rows, models as columns (landscape)
        nrows, ncols = len(phenotypes), len(models)
        figsize = (len(models) * 3, len(phenotypes) * 3)

    # Create figure with subplots
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)

    # Ensure axes is always 2D array even with single phenotype or model
    if nrows == 1 and ncols > 1:
        axes = axes.reshape(1, -1)
    elif ncols == 1 and nrows > 1:
        axes = axes.reshape(-1, 1)

    all_values = []
    for phenotype in phenotypes:
        for model_name in models:
            perf_matrix = create_performance_matrix(
                results_df, model_name, phenotype, bin_metric, cont_metric, config
            )
            all_values.extend(perf_matrix.values.flatten())

    # Global min/max for a consistent color scale
    vmin = np.nanmin(all_values)
    vmax = np.nanmax(all_values)
    cmap = 'YlOrRd'

    # Create heatmaps
    for i_phen, phenotype in enumerate(phenotypes):
        for i_mod, model_name in enumerate(models):
            # Get the correct axis based on portrait flag
            if portrait:
                ax = axes[i_mod, i_phen]  # Models as rows, phenotypes as columns
            else:
                ax = axes[i_phen, i_mod]  # Phenotypes as rows, models as columns (landscape)

            # Create performance matrix
            perf_matrix = create_performance_matrix(
                results_df, model_name, phenotype, bin_metric, cont_metric, config
            )

            # Create heatmap
            im = ax.imshow(perf_matrix.values, cmap=cmap, vmin=vmin, vmax=vmax)

            # Add grid lines
            ax.grid(True, which='minor', color='white', linewidth=1)
            ax.set_xticks(np.arange(-.5, len(perf_matrix.columns), 1), minor=True)
            ax.set_yticks(np.arange(-.5, len(perf_matrix.index), 1), minor=True)
            ax.set_xticks(range(len(perf_matrix.columns)))
            ax.set_yticks(range(len(perf_matrix.index)))

            # Add labels based on portrait setting
            if portrait:
                # Models as rows, phenotypes as columns
                if i_mod == len(models) - 1:  # Bottom row
                    ax.set_xticklabels(perf_matrix.columns, rotation=45, ha='right')
                    ax.set_xlabel('Test cohort', fontsize=tfs)
                else:
                    ax.set_xticklabels([])

                if i_phen == 0:  # Leftmost column
                    ax.set_yticklabels(perf_matrix.index)
                    ax.set_ylabel('Train cohort', fontsize=tfs)
                else:
                    ax.set_yticklabels([])
            else:
                # Landscape: phenotypes as rows, models as columns
                if i_phen == len(phenotypes) - 1:  # Bottom row
                    ax.set_xticklabels(perf_matrix.columns, rotation=45, ha='right')
                    ax.set_xlabel('Test cohort', fontsize=tfs)
                else:
                    ax.set_xticklabels([])

                if i_mod == 0:  # Leftmost column
                    ax.set_yticklabels(perf_matrix.index)
                    ax.set_ylabel('Train cohort', fontsize=tfs)
                else:
                    ax.set_yticklabels([])

            ax.tick_params(labelsize=tfs - 2)

            # Add cell annotations
            for i_cell in range(len(perf_matrix.index)):
                for j_cell in range(len(perf_matrix.columns)):
                    value = perf_matrix.values[i_cell, j_cell]
                    if not np.isnan(value):
                        text = f'{value:.2f}'
                        text_color = 'black' if value < (vmax - vmin) * 0.7 + vmin else 'white'

                        ax.text(j_cell, i_cell, text,
                                ha='center', va='center',
                                color=text_color, fontsize=tfs - 2)

            # Add titles based on portrait setting
            if portrait:
                # Models as rows, phenotypes as columns
                if i_mod == 0:  # Top row - add phenotype names
                    metric = bin_metric if phenotype == 'gender' else cont_metric
                    ax.set_title(f"{phenotype}, {metric}", fontsize=tfs, fontweight='bold')

                # Add model labels on left side
                if i_phen == 0:
                    ax.annotate(model_name, xy=(-0.6, 0.5), xycoords='axes fraction',
                                va='center', ha='center', rotation=90, fontsize=tfs, fontweight='bold')
            else:
                # Landscape: phenotypes as rows, models as columns
                if i_phen == 0:  # Top row - add model names
                    ax.set_title(model_name, fontsize=tfs, fontweight='bold')

                # Add phenotype and metric on left side
                if i_mod == 0:
                    metric = bin_metric if phenotype == 'gender' else cont_metric
                    ylabel = f'{phenotype}, {metric}'
                    ax.annotate(ylabel, xy=(-0.6, 0.5), xycoords='axes fraction',
                                va='center', ha='center', rotation=90, fontsize=tfs, fontweight='bold')

    # Add colorbar at the bottom
    cbar_ax = fig.add_axes([0.15, 0.05, 0.7, 0.02])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation='horizontal')
    cbar.ax.tick_params(labelsize=tfs - 2)

    plt.tight_layout(rect=[0, 0.07, 1, 0.98])

    # Save (PNG and TIFF) with a filename based on orientation
    orientation = "portrait" if portrait else "landscape"
    manuscript_outputs.save_figure(fig, config.figs_dir /
                f'all_models_performance_heatmaps_{bin_metric}_{cont_metric}_{orientation}')
    plt.close()


def generate_models_vs_raw_dotplots(results_df: pd.DataFrame, config: CrossCohortConfig,
                                    bin_metric: str = 'PR_AUC', cont_metric: str = 'Pearson',
                                    portrait: bool = False):
    """Dot plots of each model's performance relative to raw, per cohort pair, all models in one figure (Fig 2),
    with the sign test of config.compare_to (see CrossCohortConfig); shows Benjamini-Hochberg q-values and saves them
    to a csv.

    Args:
        results_df: DataFrame with results
        config: Configuration object
        bin_metric: Metric to use for binary phenotypes
        cont_metric: Metric to use for continuous phenotypes
        portrait: If True, phenotypes as columns and models as rows
    """
    tfs = 14  # Title font size
    models = [m for m in config.representation_paths.keys() if m != 'raw']
    phenotypes = config.phenotypes

    def create_ratio_to_raw_matrix(model_name, phenotype):
        # Get raw and model performance matrices
        raw_matrix = create_performance_matrix(
            results_df, 'raw', phenotype, bin_metric, cont_metric, config
        )
        model_matrix = create_performance_matrix(
            results_df, model_name, phenotype, bin_metric, cont_metric, config
        )

        # Calculate ratio matrix
        ratio_matrix = model_matrix.copy()
        ratio_matrix = ratio_matrix / raw_matrix
        return ratio_matrix

    # Determine layout based on portrait flag
    if portrait:
        # Phenotypes as columns, models as rows
        nrows, ncols = len(models), len(phenotypes)
        figsize = (len(phenotypes) * 3.5, len(models) * 3.5)
    else:
        # Phenotypes as rows, models as columns (landscape)
        nrows, ncols = len(phenotypes), len(models)
        figsize = (len(models) * 3.5, len(phenotypes) * 3.5)

    # Create figure with subplots
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True)

    # Ensure axes is always 2D array even with single phenotype or model
    if nrows == 1 and ncols > 1:
        axes = axes.reshape(1, -1)
    elif ncols == 1 and nrows > 1:
        axes = axes.reshape(-1, 1)

    # Get all cohort pairs (excluding same-cohort)
    all_pairs = []
    cohort_names = [f"{study}_{country}" for study, country in config.cohort_pairs]

    for source in cohort_names:
        for target in cohort_names:
            if source != target:  # Skip same-cohort predictions
                all_pairs.append((source, target))

    # Sort pairs for consistent ordering
    all_pairs.sort()

    # Get global min/max for all ratio values
    all_ratios = []
    for model_name in models:
        for phenotype in phenotypes:
            ratio_matrix = create_ratio_to_raw_matrix(model_name, phenotype)
            for source, target in all_pairs:
                if source in ratio_matrix.index and target in ratio_matrix.columns:
                    ratio = ratio_matrix.loc[source, target]
                    if not np.isnan(ratio):
                        all_ratios.append(ratio)

    ## Calculate and print ratio statistics
    if all_ratios:
        print(f"\n=== RATIO STATISTICS (n={len(all_ratios)} cross-cohort comparisons) ===")
        print(f"Min: {np.min(all_ratios):.3f}")
        print(f"Max: {np.max(all_ratios):.3f}")
        print(f"Mean: {np.mean(all_ratios):.3f}")
        print(f"Std: {np.std(all_ratios):.3f}")
        print(f"Median: {np.median(all_ratios):.3f}")
        count_better = sum(r > 1 for r in all_ratios)
        print(f"Better than raw: {count_better}/{len(all_ratios)} ({(count_better/len(all_ratios))*100:.1f}%)")


    ## Set symmetric axis limits centered at 1
    max_distance_from_1 = max(abs(np.nanmax(all_ratios) - 1), abs(1 - np.nanmin(all_ratios)))
    min_ratio = max(0, 1 - max_distance_from_1 * 1.1)  # Add 10% padding
    max_ratio = 1 + max_distance_from_1 * 1.1  # Add 10% padding

    # Process each phenotype and model
    for i_phen, phenotype in enumerate(phenotypes):
        # Extract sources and targets for this phenotype (consistent across models)
        combined_valid_pairs = []
        for model_name in models:
            ratio_matrix = create_ratio_to_raw_matrix(model_name, phenotype)
            for source, target in all_pairs:
                if source in ratio_matrix.index and target in ratio_matrix.columns:
                    if not np.isnan(ratio_matrix.loc[source, target]):
                        if (source, target) not in combined_valid_pairs:
                            combined_valid_pairs.append((source, target))

        # Sort to ensure consistent order
        combined_valid_pairs.sort()

        # y positions of the pairs
        y_positions = list(range(len(combined_valid_pairs)))

        # Process each model
        for i_mod, model_name in enumerate(models):
            # Get the correct axis based on layout flag
            if portrait:
                ax = axes[i_mod, i_phen]  # Models as rows, phenotypes as columns
            else:
                ax = axes[i_phen, i_mod]  # Phenotypes as rows, models as columns (landscape)

            ratio_matrix = create_ratio_to_raw_matrix(model_name, phenotype)

            ## Collect values for this model-phenotype
            values = []
            valid_indices = []

            for idx, (source, target) in enumerate(combined_valid_pairs):
                if source in ratio_matrix.index and target in ratio_matrix.columns:
                    ratio = ratio_matrix.loc[source, target]
                    if not np.isnan(ratio):
                        values.append(ratio)
                        valid_indices.append(idx)

            ## p-value, paired on the same cohort pairs: one-sided vs raw (model better than raw), or, with
            ## config.compare_to set, two-sided vs that reference model
            count_better_than_raw = sum(v > 1 for v in values)
            total_pairs = len(values)
            reference = getattr(config, 'compare_to', None)
            if reference is not None:  # vs a reference model, two-sided sign test (see CrossCohortConfig)
                if model_name == reference:
                    p_value = None
                else:
                    reference_matrix = create_ratio_to_raw_matrix(reference, phenotype)
                    pairs = [combined_valid_pairs[idx] for idx in valid_indices]
                    reference_wins = sum(reference_matrix.loc[s, t] > ratio_matrix.loc[s, t] for s, t in pairs)
                    p_value = binomtest(reference_wins, len(pairs), 0.5).pvalue
            else:  # sign test, binomial distribution of the number of wins over raw
                p_value = binom.sf(count_better_than_raw - 1, total_pairs, 0.5)

            # Store p-value and plot info for later processing
            if not hasattr(generate_models_vs_raw_dotplots, 'plot_data'):
                generate_models_vs_raw_dotplots.plot_data = []

            generate_models_vs_raw_dotplots.plot_data.append({
                'model': model_name,
                'phenotype': phenotype,
                'pairs_better_than_raw': count_better_than_raw,
                'n_pairs': total_pairs,
                'mean_ratio_to_raw': np.mean(values),
                'p_value': p_value,
                'ax': ax,
                'min_ratio': min_ratio,
                'max_ratio': max_ratio,
                'num_pairs': len(combined_valid_pairs)
            })

            ### Plot dots
            colors = ['forestgreen' if v > 1 else 'orangered' for v in values]
            ax.scatter([values[idx] for idx in range(len(values))],
                       [y_positions[idx] for idx in range(len(values))],
                       s=60, c=colors, alpha=0.7)

            # Add vertical line at x=1
            ax.axvline(x=1, color='gray', linestyle='-', alpha=0.5)

            # Set axis limits
            ax.set_xlim(min_ratio, max_ratio)

            # Add text labels for values
            for val, y_pos in zip(values, [y_positions[idx] for idx in range(len(values))]):
                ax.text(val, y_pos, f"{val:.2f}",
                        va='bottom', ha='center', fontsize=tfs - 2)

            # Add titles and labels based on portrait setting
            if portrait:
                # Models as rows, phenotypes as columns
                if i_mod == 0:  # Top row - add phenotype names
                    metric = bin_metric if phenotype == 'gender' else cont_metric
                    ax.set_title(f"{phenotype}\n({metric})", fontsize=tfs, fontweight='bold')

                if i_phen == 0:  # First column - add model labels
                    ax.set_ylabel("")  # Clear the default ylabel
                    ax.text(-1, 0.5, model_name,
                            transform=ax.transAxes,
                            va='center', ha='center',
                            fontsize=tfs, fontweight='bold',
                            rotation=90)
            else:
                # Landscape: phenotypes as rows, models as columns
                if i_phen == 0:  # Top row - add model names (raised when a q-value label sits above the panel)
                    ax.set_title(model_name, fontsize=tfs, fontweight='bold',
                                 pad=20 if getattr(config, 'compare_to', None) is not None else None)

                if i_mod == 0:  # First column - add phenotype labels
                    metric = bin_metric if phenotype == 'gender' else cont_metric
                    ax.set_ylabel("")  # Clear the default ylabel
                    ax.text(-1, 0.5, f"{phenotype}\n({metric})",
                            transform=ax.transAxes,
                            va='center', ha='center',
                            fontsize=tfs, fontweight='bold',
                            rotation=90)

            # Set tick positions but use empty labels (we add custom text labels)
            ax.set_yticks(y_positions)
            ax.set_yticklabels([])

            # Remove grid
            ax.grid(False)

        # For the leftmost column in each row/column - create properly aligned labels
        if portrait:
            # Find the leftmost column for each model (always column 0)
            for i_mod, model_name in enumerate(models):
                ax = axes[i_mod, 0]

                # Create text column for source cohorts
                for idx, (source, target) in enumerate(combined_valid_pairs):
                    ax.text(-0.75, y_positions[idx], source,
                            va='center', ha='right', fontsize=tfs - 2)

                # Create text column for target cohorts
                for idx, (source, target) in enumerate(combined_valid_pairs):
                    ax.text(-0.05, y_positions[idx], target,
                            va='center', ha='right', fontsize=tfs - 2)

                # Add column headers for the first model only
                if i_mod == 0:
                    ax.text(-0.75, len(combined_valid_pairs) + 0.5, "Source",
                            va='center', ha='right', fontsize=tfs - 2, fontweight='bold')
                    ax.text(-0.05, len(combined_valid_pairs) + 0.5, "Target",
                            va='center', ha='right', fontsize=tfs - 2, fontweight='bold')
        else:
            # Landscape: find the leftmost column for each phenotype
            for i_phen, phenotype in enumerate(phenotypes):
                ax = axes[i_phen, 0]

                # Create text column for source cohorts
                for idx, (source, target) in enumerate(combined_valid_pairs):
                    ax.text(-0.75, y_positions[idx], source,
                            va='center', ha='right', fontsize=tfs - 2)

                # Create text column for target cohorts
                for idx, (source, target) in enumerate(combined_valid_pairs):
                    ax.text(-0.05, y_positions[idx], target,
                            va='center', ha='right', fontsize=tfs - 2)

                # Add column headers
                ax.text(-0.75, len(combined_valid_pairs) + 0.5, "Source",
                        va='center', ha='right', fontsize=tfs - 2, fontweight='bold')
                ax.text(-0.05, len(combined_valid_pairs) + 0.5, "Target",
                        va='center', ha='right', fontsize=tfs - 2, fontweight='bold')

    # Add unified x-axis title at the bottom center
    fig.text(0.5, 0.01, "Ratio to raw model performance",
             ha='center', fontsize=tfs, fontweight='bold')

    # Apply corrections and add p-value/q-value text
    if hasattr(generate_models_vs_raw_dotplots, 'plot_data'):
        reference = getattr(config, 'compare_to', None)
        # the reference model of a baseline comparison has no p-value
        plot_data = [data for data in generate_models_vs_raw_dotplots.plot_data if data['p_value'] is not None]
        all_pvals = [data['p_value'] for data in plot_data]

        if len(all_pvals) > 0:
            # Apply FDR correction
            fdr_corrected = false_discovery_control(all_pvals, method='bh')

            # Also save the numbers behind the figure's q-values
            stats_df = pd.DataFrame([{k: v for k, v in d.items() if k not in ('ax', 'min_ratio', 'max_ratio', 'num_pairs')}
                                     for d in plot_data]).assign(q_value_fdr=fdr_corrected, stat_test='sign_test')
            stats_name = f'models_vs_raw_stats_{bin_metric}_{cont_metric}_sign_test.csv' if reference is None \
                else f'models_vs_{reference}_stats_{bin_metric}_{cont_metric}_sign_test.csv'
            stats_df.drop_duplicates(['model', 'phenotype']).to_csv(config.figs_dir / stats_name, index=False)

            # Add q-values to plots
            for i, data in enumerate(plot_data):
                q_value = fdr_corrected[i]
                q_text = round_pvals(q_value, p_thresh=None).replace('p=', 'q=').replace('p<', 'q<').replace('q=1', 'n.s.')
                if reference is not None:  # the q-value is not vs raw here: say what it compares, above the panel
                    data['ax'].text(0, 1.01, f"{data['model']} vs {reference}: {q_text}", transform=data['ax'].transAxes,
                                    va='bottom', ha='left', fontsize=tfs - 4)
                    continue

                data['ax'].text(data['min_ratio'] + 0.05 * (data['max_ratio'] - data['min_ratio']),
                                data['num_pairs'] * 0.95,
                                q_text,
                                va='top', ha='left', fontsize=tfs - 2)

        # Clear the stored data for next call
        delattr(generate_models_vs_raw_dotplots, 'plot_data')

    # Add custom legend in bottom right corner
    legend_x = 0.85  # Position from left edge of figure (0 to 1)
    legend_y = 0.02  # Position from bottom edge of figure (0 to 1)


    # Add arrows and text
    from matplotlib.patches import FancyArrowPatch

    arrow_left = FancyArrowPatch((legend_x + 0.02, legend_y + 0.02), (legend_x - 0.02, legend_y + 0.02),
                                 transform=fig.transFigure, arrowstyle='->',
                                 color='orangered', linewidth=3)
    fig.patches.append(arrow_left)

    arrow_right = FancyArrowPatch((legend_x + 0.04, legend_y + 0.02), (legend_x + 0.08, legend_y + 0.02),
                                  transform=fig.transFigure, arrowstyle='->',
                                  color='forestgreen', linewidth=3)
    fig.patches.append(arrow_right)

    fig.text(legend_x - 0, legend_y, 'worse', fontsize=10, color='orangered',
             ha='center', va='center')
    fig.text(legend_x + 0.06, legend_y, 'better', fontsize=10, color='forestgreen',
             ha='center', va='center')

    # Adjust layout and save
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.06)  # Make room for x-axis title

    # Save with appropriate filename based on orientation
    orientation = "portrait" if portrait else "landscape"
    correction_suffix = "_fdr"
    test_suffix = "_sign_test"
    if getattr(config, 'compare_to', None) is not None:
        test_suffix = f"_vs_{config.compare_to}_sign_test"
    # saved as PNG and TIFF
    manuscript_outputs.save_figure(fig, config.figs_dir / f'all_models_vs_raw_dotplot_{bin_metric}_{cont_metric}_{orientation}{correction_suffix}{test_suffix}')
    plt.close()


def analyze_results(config: CrossCohortConfig):
    """Fig 2: dot plots with FDR-corrected q-values, landscape and portrait"""
    results_df = pd.read_csv(config.results_dir / 'cross_cohort_results.csv')

    generate_models_vs_raw_dotplots(results_df, config, portrait=False)
    generate_models_vs_raw_dotplots(results_df, config, portrait=True)

    print('done visualization')
    return


_handlers_set = False


def run_experiment(config: CrossCohortConfig):
    """Main experiment runner"""
    # Never overwrite a finished experiment
    if (config.results_dir / 'cross_cohort_results.csv').exists():
        raise FileExistsError(f"{config.results_dir / 'cross_cohort_results.csv'} already exists; use a new experiment_name")

    # Save config
    with open(config.results_dir / 'config.txt', 'w') as f:
        for key, value in config.__dict__.items():
            f.write(f"{key}: {value}\n")
        for key, value in run_environment_info().items():
            f.write(f"{key}: {value}\n")

    # Load metadata
    metadata = pd.read_csv(config.metadata_file, index_col='SampleName', low_memory=False)

    # Filter for complete cases in all phenotypes
    complete_samples = metadata[config.phenotypes].dropna().index
    metadata = metadata.loc[complete_samples]

    global _handlers_set
    if not _handlers_set:   # LabUtils allows setting the log handlers only once per process
        sethandlers(file_dir=config_global.log_dir)
        _handlers_set = True
    os.chdir(JOBS_DIR)

    # the whole experiment runs in this process (one queue job, see submit_as_queue_job)
    results = []

    # Train models and evaluate on source and target cohorts
    for model_name, rep_path in config.representation_paths.items():
        print(f"Processing model: {model_name}")
        for phenotype in config.phenotypes:
            print(f"Processing phenotype: {phenotype}")
            for source_cohort in config.cohort_pairs:
                print(f"Training on source cohort: {source_cohort}")
                source_data = get_cohort_data(metadata, *source_cohort)

                # Train-test split for source cohort
                train_samples, test_samples = train_test_split(
                    source_data.index,
                    test_size=config.test_frac,
                    random_state=config.random_seed
                )

                # Train model and evaluate on source cohort
                trained_model, source_metrics = process_experiment(
                    model_name, rep_path, source_data,
                    train_samples, test_samples,
                    phenotype, source_cohort, config
                )

                # Save source cohort results
                source_result = {
                    'model': model_name,
                    'phenotype': phenotype,
                    'source_study': source_cohort[0],
                    'source_country': source_cohort[1],
                    'target_study': source_cohort[0],
                    'target_country': source_cohort[1],
                    'is_source': True,
                    **source_metrics
                }
                results.append(source_result)

                # Evaluate on all target cohorts
                for target_cohort in config.cohort_pairs:
                    if target_cohort != source_cohort:
                        print(f"Evaluating on target cohort: {target_cohort}")
                        target_data = get_cohort_data(metadata, *target_cohort)
                        target_y = target_data[phenotype]

                        # Load and preprocess target data
                        X = pd.read_csv(rep_path, index_col=0)

                        ### Find common samples between X and target_y
                        common_samples = X.index.intersection(target_y.index)
                        if len(common_samples) == 0:
                            print(f"Warning: No common samples between model {model_name} and target cohort {target_cohort}")
                            continue
                        # Use only common samples
                        target_X = X.loc[common_samples]
                        target_y = target_y.loc[common_samples]
                        print(f"num samples in target cohort: {len(common_samples)} ({len(target_X)})")

                        # Evaluate on target cohort
                        is_binary = phenotype == 'gender'
                        target_metrics = evaluate_predictions(
                            target_y,
                            trained_model.predict(target_X),
                            is_binary
                        )

                        # Save target cohort results
                        target_result = {
                            'model': model_name,
                            'phenotype': phenotype,
                            'source_study': source_cohort[0],
                            'source_country': source_cohort[1],
                            'target_study': target_cohort[0],
                            'target_country': target_cohort[1],
                            'is_source': False,
                            **target_metrics
                        }
                        results.append(target_result)


    # Save all results
    results_df = pd.DataFrame(results)
    results_df.to_csv(config.results_dir / 'cross_cohort_results.csv', index=False)


def _queue_job(config: CrossCohortConfig):
    """Runs on the compute node: the queue worker has already set the log handlers there."""
    global _handlers_set
    _handlers_set = True
    run_experiment(config)


def submit_as_queue_job(config: CrossCohortConfig):
    """Run run_experiment as one job on the cluster queue.
    The code version and the input checksums are recorded here, on the submitting host (compute nodes have no git),
    and written to config.txt with the rest of the config."""
    if (config.results_dir / 'cross_cohort_results.csv').exists():
        raise FileExistsError(f"{config.results_dir / 'cross_cohort_results.csv'} already exists; use a new experiment_name")
    config.submitted_from = run_environment_info()
    config.input_checksums = manuscript_outputs.input_checksums([config.metadata_file, *config.representation_paths.values()])
    global _handlers_set
    if not _handlers_set:
        sethandlers(file_dir=config_global.log_dir)
        _handlers_set = True
    os.chdir(JOBS_DIR)
    # job name: analyses that run at the same time need different names (see predict_phen_regression_kfold.Config)
    with config_global.qp(jobname=getattr(config, 'queue_jobname', 'xCoh'), q=['himem8.q', 'himem7.q'], _trds_def=10,
                          _mem_def='40G', _tryrerun=False) as q:
        q.startpermanentrun()
        q.wait([q.method(_queue_job, (config,))])


if __name__ == "__main__":
    # Run the analysis (one queue job), then Fig 2 (dot plots, landscape and portrait, FDR q-values)
    # and S4 Fig (heatmaps of absolute performance, landscape and portrait).
    config = CrossCohortConfig()
    submit_as_queue_job(config)
    results_df = pd.read_csv(config.results_dir / 'cross_cohort_results.csv')
    analyze_results(config)
    generate_model_heatmaps(results_df, config, portrait=False)
    generate_model_heatmaps(results_df, config, portrait=True)
