"""
Baseline: vanilla (standard, non-masked) autoencoder.

Identical to the 30% masked autoencoder except for masking: the same training code (autoencoder.experiment_ae =
experiment_masking without masks), the same table and seeded 90/10 split (the same 76,827 training samples), input
log10(RA) + 2, 1 layer, 1024 dimensions, GELU, batch norm, dropout 0.25, lr 0.0005, 350 epochs, loss on all entries.
The batch size is 128, as for the masked autoencoders (prepare_data's default; the model name says bs256).

  train - one queue job; model to Masking_sweep/Models/<MODEL_NAME>_{encoder,decoder}.ckpt and the training figure
          to Masking_sweep/<MODEL_NAME>_perform.png
  embed - encoder applied to all samples, input log10(RA) + 2 (extract_representations.MAE_representations)
          -> Representations/Baselines/<MODEL_NAME>__embInputPlus2.csv

Usage, from the repository root:
    python -m LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.Baselines.vanilla_ae train|embed
"""
import os
import sys

from LabData import config_global
from LabUtils.addloglevels import sethandlers
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction import manuscript_outputs
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.Baselines import common
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.CreateRepresentation import autoencoder

# the paper's 30% masked AE (10K_D2_Lifeline_deep_bf500_90d_..._dim1024_lr0.0005_bs256_e350_MSE_DO25_1Ls_GELU_BN_lossMasked_mask_mf30_mv-2_NM),
# without the masking settings
HYPERPARAMETERS = {
    'train_mb_data_name': common.SPECIES_TABLE.name,
    'do_log': True, 'do_norm': False, 'min_zero': False, 'move_by': common.INPUT_SHIFT,
    'encoding_dim': 1024, 'num_epochs': 350, 'batch_size': 256,  # batch_size only enters the name (see above)
    'learning_rate': 0.0005, 'dropout_rate': 0.25, 'num_layers': 1, 'activation_fn_name': 'GELU',
}
MODEL_NAME = ('10K_D2_Lifeline_deep_bf500_90d_AE__min0001_log10UnNormed_Plus2_dim1024_lr0.0005_bs256_e350_MSE_DO25_'
              '1Ls_GELU_BN')


def train_job(hyperparameters):
    """Runs on a compute node."""
    autoencoder.experiment_ae(hyperparameters)


def train():
    for part in ('encoder', 'decoder'):
        assert not autoencoder.MASKING_MODELS_DIR.joinpath(f'{MODEL_NAME}_{part}.ckpt').exists(), \
            f'{MODEL_NAME}_{part}.ckpt already exists, not overwriting'
    sethandlers(file_dir=config_global.log_dir)
    os.chdir(manuscript_outputs.JOBS_DIR)
    with config_global.qp(jobname='aeVanl', q=['himem8.q', 'himem7.q'], _trds_def=20, _mem_def='40G', _tryrerun=False, max_r=10) as q:
        q.startpermanentrun()
        q.wait([q.method(train_job, (HYPERPARAMETERS,))])
    print('saved:', [p.name for p in autoencoder.MASKING_MODELS_DIR.glob(f'{MODEL_NAME}_*.ckpt')])


def embed():
    from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.DonwstreamTasks.extract_representations import MAE_representations
    MAE_representations(MODEL_NAME, HYPERPARAMETERS['activation_fn_name'], HYPERPARAMETERS['dropout_rate'],
                        input_shift=common.INPUT_SHIFT, output_dir=common.OUTPUT_DIR)


if __name__ == '__main__':
    {'train': train, 'embed': embed}[sys.argv[1]]()
