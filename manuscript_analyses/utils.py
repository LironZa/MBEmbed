"""Shared helpers: abundance transformations, subsampling, p-value formatting and run provenance."""
import pandas as pd
import numpy as np
from pathlib import Path


def subsample_dataset(ys, subsample_size, is_binary):
    """Random subsample of ys (a Series), without replacement, using np.random. Continuous phenotype: subsample_size
    random samples. Binary phenotype (0/1): a balanced sample, subsample_size // 2 positives and the rest negatives,
    in shuffled order."""
    if not is_binary:
        # If the variable is continuous, choose [subsample_size] samples at random
        indices = np.random.choice(len(ys), subsample_size, replace=False)
        subsampled_ys = ys.iloc[indices]
    else:
        # If the variable is binary, choose [.5 * subsample_size] random positive samples and
        # [.5 * subsample_size] random negative samples
        positive_indices = np.where(ys == 1)[0]
        negative_indices = np.where(ys == 0)[0]

        positive_sample_size = subsample_size // 2
        negative_sample_size = subsample_size - positive_sample_size  # Adjust in case of odd subsample_size

        positive_subsample_indices = np.random.choice(positive_indices, positive_sample_size, replace=False)
        negative_subsample_indices = np.random.choice(negative_indices, negative_sample_size, replace=False)

        subsampled_indices = np.concatenate([positive_subsample_indices, negative_subsample_indices])
        np.random.shuffle(subsampled_indices)  # Shuffle the indices to mix positives and negatives
        subsampled_ys = ys.iloc[subsampled_indices]

    return subsampled_ys


def mb_data_preprocessing(mb_df, min_zero, do_log, do_norm, move_by=0):
    """log10 (if do_log), then + move_by. min_zero and do_norm are kept in the signature and must be False."""
    assert not min_zero and not do_norm, 'min_zero and do_norm are not supported'
    if do_log:
        mb_df = np.log10(mb_df)
    if move_by != 0:
        mb_df = mb_df + move_by
    print(f"do log = {do_log}, min zero = {min_zero}")
    print(mb_df)
    return mb_df


def round_pvals(pvalue, p_thresh=None):
    if p_thresh is not None and pvalue > p_thresh:
        return "n.s."
    if pvalue == 0:
        return "p<10^-300"
    if pvalue >= 0.0001:
        return f"p={pvalue:.1g}"
    power = int(np.ceil(np.log10(pvalue)))
    return f"p<10^{power}"


def run_environment_info():
    """Code and library versions of the current run. Written into each experiment's config.txt, so that a results
    folder records what produced it."""
    import subprocess
    import sys
    import lightgbm
    import sklearn

    def git(*args):
        try:
            return subprocess.run(['git', *args], capture_output=True, text=True,
                                  cwd=Path(__file__).parent).stdout.strip()
        except FileNotFoundError:  # git not available
            return 'unavailable (git not available)'

    return {
        'git_commit': git('rev-parse', 'HEAD'),
        'git_uncommitted_changes': git('status', '--porcelain', '--untracked-files=no'),  # empty = clean
        'python': sys.executable,
        'lightgbm_version': lightgbm.__version__,
        'sklearn_version': sklearn.__version__,
        'numpy_version': np.__version__,
        'pandas_version': pd.__version__,
    }
