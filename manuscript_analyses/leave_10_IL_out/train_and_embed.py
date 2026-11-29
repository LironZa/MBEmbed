"""
Pretraining without 10_IL (the Human Phenotype Project cohort; 'HPP' in code and file names): the 30% masked
autoencoder retrained on all cohorts except 10_IL, so that 10_IL is a cohort the encoder has never seen; then the
embeddings of all samples with it.

train - training data: DATA/D2_Lifeline_deep_noHPP_bf500_full_mb.csv = the pretraining table
        (10K_D2_Lifeline_deep_bf500_full_mb.csv) without the 10_IL samples (74,280 of 85,364 samples); same 902
        species, same column and row order; built here once.
        Training: autoencoder.experiment_masking with the 30% model's hyperparameters (dim 1024, lr 0.0005, 350 epochs,
        dropout 0.25, 1 layer, GELU, mask fraction 0.3, mask value -2, loss on masked entries, input log10(RA) + 2,
        internal 90/10 split with seed 42). experiment_masking calls prepare_data(data) without a batch size, so the
        batch size is 128, as for the paper's models (whose names say bs256).
        Output: Masking_sweep/Models/<MODEL_NAME>_{encoder,decoder}.ckpt and the training figure
        Masking_sweep/<MODEL_NAME>_perform.png. One queue job.
embed - embeddings of all pretraining samples (10_IL included) with this encoder, input log10(RA) + 2
        (extract_representations.MAE_representations) -> Representations/10K_D2_LLD_2024/<MODEL_NAME>__embInputPlus2.csv
Nothing existing is overwritten.

Usage, from the repository root:
    python -m LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.LeaveHPPOut.train_and_embed train|embed
"""
import os
import sys
from pathlib import Path

import pandas as pd

from LabData import config_global
from LabUtils.addloglevels import sethandlers
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction import manuscript_outputs
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.CreateRepresentation import autoencoder

BASE_DIR = Path(config_global.analyses_base_dir).joinpath('10K_MicrobiomeModelling')
DATA_DIR = BASE_DIR.joinpath('DATA')
FULL_TABLE = DATA_DIR.joinpath('10K_D2_Lifeline_deep_bf500_full_mb.csv')
FULL_METADATA = DATA_DIR.joinpath('10K_D2_Lifeline_deep_bf500_full_mb_metadata.csv')
NO_HPP_TABLE_NAME = 'D2_Lifeline_deep_noHPP_bf500_full_mb.csv'   # the name sets the model name (part before '_bf')
HPP_STUDY_TYPE = 10

# the paper's 30% model: 10K_D2_Lifeline_deep_bf500_90d_min0001_log10UnNormed_Plus2_dim1024_lr0.0005_bs256_e350_MSE_DO25_1Ls_GELU_BN_lossMasked_mask_mf30_mv-2_NM
HYPERPARAMETERS = {
    'train_mb_data_name': NO_HPP_TABLE_NAME,
    'do_log': True, 'do_norm': False, 'min_zero': False, 'move_by': 2,
    'encoding_dim': 1024, 'num_epochs': 350, 'batch_size': 256,  # batch_size only enters the model name (see above)
    'learning_rate': 0.0005, 'dropout_rate': 0.25, 'num_layers': 1, 'activation_fn_name': 'GELU',
    'mask_fraction': 0.3, 'mask_value': -2,
}
# the encoder's name, as experiment_masking builds it from the table name and the hyperparameters
MODEL_NAME = ('J_D2_Lifeline_deep_noHPP_bf500_90d_min0001_log10UnNormed_Plus2_dim1024_lr0.0005_bs256_e350_MSE_'
                       'DO25_1Ls_GELU_BN_lossMasked_mask_mf30_mv-2_NM')


def build_no_hpp_table():
    path = DATA_DIR.joinpath(NO_HPP_TABLE_NAME)
    if path.exists():
        return path
    table = pd.read_csv(FULL_TABLE, index_col=0)
    study_type = pd.read_csv(FULL_METADATA, index_col=0, usecols=['SampleName', 'StudyTypeID'], low_memory=False)['StudyTypeID']
    is_hpp = (study_type.reindex(table.index) == HPP_STUDY_TYPE).values
    assert is_hpp.sum() == 11084, f'expected 11,084 HPP samples, found {is_hpp.sum()}'
    table.loc[~is_hpp].to_csv(path)
    print(f'saved {(~is_hpp).sum()} samples (all cohorts except HPP) to {path}')
    return path


def train(hyperparameters):
    """Runs on a compute node."""
    autoencoder.experiment_masking(hyperparameters)


def main():
    build_no_hpp_table()
    for part in ('encoder', 'decoder'):
        assert not autoencoder.MASKING_MODELS_DIR.joinpath(f'{MODEL_NAME}_{part}.ckpt').exists(), \
            f'{MODEL_NAME}_{part}.ckpt already exists, not overwriting'
    sethandlers(file_dir=config_global.log_dir)
    os.chdir(manuscript_outputs.JOBS_DIR)
    with config_global.qp(jobname='aeNoHP', q=['himem8.q', 'himem7.q'], _trds_def=20, _mem_def='40G', _tryrerun=False, max_r=10) as q:
        q.startpermanentrun()
        q.wait([q.method(train, (HYPERPARAMETERS,))])
    print('done:', [p.name for p in autoencoder.MASKING_MODELS_DIR.glob(f'{MODEL_NAME}_*.ckpt')])


def embed():
    from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.DonwstreamTasks.extract_representations import MAE_representations
    MAE_representations(MODEL_NAME, HYPERPARAMETERS['activation_fn_name'], HYPERPARAMETERS['dropout_rate'], input_shift=2)


if __name__ == '__main__':
    {'train': main, 'embed': embed}[sys.argv[1]]()
