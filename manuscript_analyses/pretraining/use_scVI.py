"""
scVI baseline representation: scVI trained on pseudo-counts of the pretraining species table (relative abundance x
uniquely mapped reads), with a batch label made of country, study type, collection kit (Genotek or swab), library
preparation (Nextera or not) and collection year. Output used by the paper: SCVI_DIR/exp4_context_bf500_gene-batch/scvi_representations.csv
"""
import os
import random
import numpy as np

### for reproducibility
SEED = 42
def set_seed(seed):
    # 1. Set CUDA environment variables (BEFORE importing CUDA-related libraries):
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096'
    import torch  # Import torch AFTER CUDA env vars
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    import pytorch_lightning as pl
    # 2. Set seeds for all relevant components (AFTER importing libraries):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed, workers=True)  # Lightning seed

set_seed(SEED)

import pandas as pd
from pathlib import Path
import json
import scvi
import anndata as ad

from LabData import config_global as config
from LabData.Defs import study_types

BASE_DIR = Path(config.analyses_base_dir).joinpath('10K_MicrobiomeModelling')
DATA_DIR = BASE_DIR.joinpath('DATA')
SCVI_DIR = BASE_DIR.joinpath('scVI')

def load_arrange_data():
    """Load the species table and its metadata, convert relative abundances to pseudo-counts (relative abundance x
    uniquely mapped reads) and return an AnnData with the batch label (country, study type, collection kit (Genotek or
    swab), library preparation (Nextera or not), collection year) in obs['batch-context']."""
    mb_df = pd.read_csv(DATA_DIR.joinpath('10K_D2_Lifeline_deep_bf500_full_mb.csv'), index_col=0)
    mt_df = pd.read_csv(DATA_DIR.joinpath('10K_D2_Lifeline_deep_bf500_full_mb_metadata.csv'), index_col=0, low_memory=False)

    #### convert RA to pseudo counts

    # values at the detection floor (1e-4) are undetected: set them to 0
    mb_df = mb_df.replace(to_replace=.0001, value=0)

    # multiply RAs with the sample's mapped read count; samples without a read count are removed
    mt_df = mt_df.dropna(subset=['URSMapUniq'])
    mb_df = mb_df.loc[mt_df.index]
    total_counts = mt_df['URSMapUniq']

    pc_mb_df = mb_df.copy()
    for index, row in mb_df.iterrows():
        pc_mb_df.loc[index] = row * total_counts[index]

    pc_mb_df = pc_mb_df.astype(int)  # pseudo-counts are truncated to integers (values < 1 become 0)


    #### create the batch labels
    mt_df['Date_year'] = pd.to_datetime(mt_df['Date'], errors='coerce').dt.year
    mt_df['batch_name'] = mt_df.apply(lambda x: f"{x['country']}_{study_types[x['StudyTypeID']]}_"
                                                f"{'Genotek' if x['IsGenotek'] else 'swab'}_"
                                                f"{'Nextera' if x['Nextera']==True else ''}_{x['Date_year']}",
                                      axis=1)

    #### create adata for scVI
    adata = ad.AnnData(pc_mb_df)  # Create AnnData object

    # Add batch information to adata
    adata.obs['batch-context'] = mt_df['batch_name'].astype('category')  # convert to categorical
    adata.obs['URSMapUniq'] = mt_df['URSMapUniq']

    return adata


def run_scVI():
    """Train scVI on the pseudo-counts and save the model, the latent representations (scvi_representations.csv) and
    the configuration under SCVI_DIR/<model_name>."""
    ### define params

    general_hps = {}
    general_hps['random_seed'] = SEED
    general_hps['model_name'] = 'exp4_context_bf500_gene-batch'
    general_hps['batch_key'] = 'batch-context'
    model_hps = {}
    model_hps['n_layers'] = 2
    model_hps['n_hidden'] = 512
    model_hps['n_latent'] = 256
    model_hps['gene_likelihood'] = 'zinb'
    model_hps['dispersion'] = 'gene-batch'
    model_hps['latent_distribution'] = 'normal'
    model_hps['encode_covariates'] = True
    model_hps['batch_representation'] = 'embedding'
    model_hps['batch_embedding_kwargs'] = {'embedding_dim': 5}
    train_hps = {}
    train_hps['max_epochs'] = 50
    train_hps['accelerator'] = 'auto'
    train_hps['batch_size'] = 128
    train_hps['validation_size'] = .05
    train_hps['early_stopping'] = True
    train_hps['early_stopping_patience'] = 3
    train_hps['enable_checkpointing'] = True
    train_hps['simple_progress_bar'] = False
    train_hps['plan_kwargs'] = {'lr': 0.001, 'n_epochs_kl_warmup': 6,
                                'reduce_lr_on_plateau': True, 'lr_patience': 2}
    train_hps['enable_model_summary'] = True

    ### get data
    adata = load_arrange_data()

    #### scVI's anndata setup
    scvi.model.SCVI.setup_anndata(adata, batch_key=general_hps['batch_key'])

    ### create scVI model, and train
    model = scvi.model.SCVI(adata, **model_hps)
    model.train(**train_hps)

    ### model dir
    model_dir = SCVI_DIR.joinpath(f"{general_hps['model_name']}")
    model_dir.mkdir(exist_ok=True)


    ### save the trained model
    model_save_path = model_dir.joinpath(f"scvi_model_{general_hps['model_name']}")
    model.save(model_save_path, overwrite=True)


    ### save the representations as a DataFrame
    latent_representation = model.get_latent_representation() #returns numpy array
    latent_df = pd.DataFrame(latent_representation, index=adata.obs_names)  # Use adata.obs_names for index

    representation_save_path = model_dir.joinpath(f"scvi_representations.csv")
    latent_df.to_csv(representation_save_path)  # Save as CSV


    ### save configuration parameters
    config = {**general_hps, **model_hps, **train_hps}
    config_save_path = model_dir.joinpath(f"scvi_config.json")
    with open(config_save_path, "w") as f:
        json.dump(config, f, indent=4)  # Save as JSON with indentation


    print(f"SCVI model saved to: {model_save_path}")
    print(f"Latent representations saved to: {representation_save_path}")
    print(f"Configuration saved to: {config_save_path}")

    return latent_df

if __name__ == '__main__':
    run_scVI()
