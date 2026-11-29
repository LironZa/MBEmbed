"""
The 90/10 split the masked autoencoders were trained with, made explicit and saved.

autoencoder.prepare_data splits the table it is given into 90% training and 10% internal validation with
torch.utils.data.random_split and a generator seeded with 42. The masked autoencoders were trained on the pretraining
table DATA/10K_D2_Lifeline_deep_bf500_full_mb.csv (85,364 samples): 76,827 samples for training and 8,537 for the
validation curves. The split is re-created here with the same procedure and saved, so that other analyses use exactly
the same samples:
  - the fitted baselines (PCA, vanilla autoencoder) use only the masked autoencoder's training samples;
  - the datasets / metadata supplementary table reports the training / validation counts per cohort.

Output: DATA/Pretraining_validation_split/10K_D2_Lifeline_deep_bf500_pretraining_split_assignment.csv
        (one row per sample of the pretraining table: row number, cohort, pretraining_role = train / validation)

Usage, from the repository root:
    python -m LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.CreateRepresentation.pretraining_split
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import random_split

from LabData import config_global

BASE_DIR = Path(config_global.analyses_base_dir).joinpath('10K_MicrobiomeModelling')
DATA_DIR = BASE_DIR.joinpath('DATA')
PRETRAINING_TABLE = DATA_DIR.joinpath('10K_D2_Lifeline_deep_bf500_full_mb.csv')
PRETRAINING_METADATA = DATA_DIR.joinpath('10K_D2_Lifeline_deep_bf500_ex_feats_full_mb_metadata.csv')
ASSIGNMENT_FILE = DATA_DIR.joinpath('Pretraining_validation_split', '10K_D2_Lifeline_deep_bf500_pretraining_split_assignment.csv')
SPLIT_SEED, SPLIT_RATIO = 42, 0.9   # autoencoder.seed and the default split_ratio of autoencoder.prepare_data


def recreate_split(n_samples):
    """Boolean array over the rows of the table given to prepare_data: True = internal validation sample.
    Same calls as autoencoder.prepare_data: generator seeded with 42, random_split into [int(0.9 n), rest]."""
    generator = torch.Generator()
    generator.manual_seed(SPLIT_SEED)
    train_size = int(SPLIT_RATIO * n_samples)
    _, validation_part = random_split(range(n_samples), [train_size, n_samples - train_size], generator=generator)
    is_validation = np.zeros(n_samples, dtype=bool)
    is_validation[list(validation_part.indices)] = True
    return is_validation


def training_samples(sample_names):
    """Boolean array over sample_names: True = the sample was in the masked autoencoder's training part."""
    role = pd.read_csv(ASSIGNMENT_FILE, index_col=0)['pretraining_role'].reindex(sample_names)
    assert role.notna().all(), 'some samples are not in the pretraining table'
    return (role == 'train').values


def main():
    if ASSIGNMENT_FILE.exists():
        print(f'{ASSIGNMENT_FILE} already exists, not overwriting')
        return
    table = pd.read_csv(PRETRAINING_TABLE, index_col=0, usecols=[0])
    metadata = pd.read_csv(PRETRAINING_METADATA, index_col='SampleName', usecols=['SampleName', 'StudyTypeID', 'country'],
                           low_memory=False).reindex(table.index)
    is_validation = recreate_split(len(table))
    assignment = pd.DataFrame({'row_in_full_table': np.arange(len(table)),
                               'cohort': metadata['StudyTypeID'].astype(int).astype(str) + '_' + metadata['country'],
                               'pretraining_role': np.where(is_validation, 'validation', 'train')}, index=table.index)
    ASSIGNMENT_FILE.parent.mkdir(parents=True, exist_ok=True)
    assignment.to_csv(ASSIGNMENT_FILE)
    print(f'saved {ASSIGNMENT_FILE}: {(~is_validation).sum()} train, {is_validation.sum()} validation')


if __name__ == '__main__':
    main()
