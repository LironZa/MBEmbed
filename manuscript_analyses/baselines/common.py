"""
Shared inputs and outputs of the baseline representations.

Every baseline starts from the same table as the masked autoencoders: the pretraining species table (85,364 samples x
902 species, relative abundances, undetected = 1e-4). Fitted methods (PCA, vanilla autoencoder) use only the samples
the masked autoencoder was trained on (76,827; pretraining_split.py). Each method writes one representation file
(samples x features) to Representations/Baselines/, which run_and_compare.py reads like any other representation.
"""
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction import manuscript_outputs
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.CreateRepresentation import pretraining_split

BASE_DIR = manuscript_outputs.BASE_DIR
SPECIES_TABLE = pretraining_split.PRETRAINING_TABLE
OUTPUT_DIR = BASE_DIR.joinpath('Representations', 'Baselines')   # the baseline representations (inputs of the analyses)
DETECTION_FLOOR = 1e-4
INPUT_SHIFT = 2  # the masked autoencoder's input: log10(RA) + 2


def load_species_table():
    import pandas as pd
    return pd.read_csv(SPECIES_TABLE, index_col=0)


def masked_ae_training_samples(table):
    """Boolean array over the table's rows: the samples the 30% masked autoencoder was trained on."""
    return pretraining_split.training_samples(table.index)


def output_path(name):
    """Path of a baseline representation file. Never overwrites an existing one."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR.joinpath(f'{name}.csv')
    if path.exists():
        raise FileExistsError(f'{path} already exists, not overwriting')
    return path
