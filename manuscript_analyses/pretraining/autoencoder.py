"""
Masked autoencoder training (and the vanilla autoencoder: the same code with masking off).

Input: the pretraining species table (relative abundances), pre-processed by mb_data_preprocessing (log10, then +2).
The data are split 90/10 into training and internal validation with a generator seeded with 42 (prepare_data).
Masked training (experiment_masking): in every batch, each sample gets its own random mask over mask_fraction of the
species; masked entries are replaced by mask_value and the MSE loss is computed on the masked entries only.
Vanilla training (experiment_ae): no masking, MSE loss on all entries.
The encoder and decoder are saved to MASKING_MODELS_DIR/<model name>_{encoder,decoder}.ckpt and the training figure
to MASKING_DIR/<model name>_perform.png; the model name is built from the hyperparameters.
"""
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import gridspec
matplotlib.use('Agg')
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import torch.nn.functional as F
import torch.optim as optim
from scipy.stats import pearsonr
from sklearn.metrics import explained_variance_score
from sklearn.utils import check_random_state
import sklearn
import random

from LabData.DataAnalyses.MicrobiomeModelling.utils import mb_data_preprocessing
from LabData import config_global as config
from LabUtils.addloglevels import sethandlers

BASE_DIR = Path(config.analyses_base_dir).joinpath('10K_MicrobiomeModelling')
DATA_DIR = BASE_DIR.joinpath('DATA')
MASKING_DIR = BASE_DIR.joinpath('Masking_sweep')
MASKING_DIR.mkdir(exist_ok=True)
MASKING_MODELS_DIR = MASKING_DIR.joinpath('Models')
MASKING_MODELS_DIR.mkdir(exist_ok=True)
JOBS_DIR = BASE_DIR.joinpath('jobs')   # working folder of the cluster queue jobs (their logs)

activation_fn_dict = {'ReLU': nn.ReLU, 'LeakReLU': nn.LeakyReLU, 'tanh': nn.Tanh,
                      'SELU': nn.SELU, 'mish': nn.Mish, 'GELU': nn.GELU}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
seed = 42


def set_global_env():
    """Prints the library versions and seeds numpy, torch and random."""
    print("Python version:", sys.version)
    print("NumPy version:", np.__version__)
    print("PyTorch version:", torch.__version__)
    print("scikit-learn version:", sklearn.__version__)

    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    check_random_state(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class FlexibleEncoder(nn.Module):
    """One linear layer (input_dim -> encoding_dim), batch normalisation, activation, dropout."""
    def __init__(self, input_dim, encoding_dim, num_layers, dropout_rate, activation_fn):
        super(FlexibleEncoder, self).__init__()
        assert num_layers == 1, 'only the one-layer architecture is implemented'
        layers = []
        current_dim = input_dim

        layers.append(nn.Linear(current_dim, encoding_dim))
        layers.append(nn.BatchNorm1d(encoding_dim))
        layers.append(activation_fn())
        layers.append(nn.Dropout(dropout_rate))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class FlexibleDecoder(nn.Module):
    """One linear layer (encoding_dim -> output_dim)."""
    def __init__(self, encoding_dim, output_dim, num_layers, dropout_rate, activation_fn):
        super(FlexibleDecoder, self).__init__()
        assert num_layers == 1, 'only the one-layer architecture is implemented'
        layers = []
        current_dim = encoding_dim

        layers.append(nn.Linear(current_dim, output_dim))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class FlexibleAutoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim, num_layers, dropout_rate, activation_fn):
        super(FlexibleAutoencoder, self).__init__()
        self.encoder = FlexibleEncoder(input_dim, encoding_dim, num_layers, dropout_rate, activation_fn)
        self.decoder = FlexibleDecoder(encoding_dim, input_dim, num_layers, dropout_rate, activation_fn)

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x



def load_encoder_flx(model_path, input_dim, encoding_dim, num_layers, dropout_rate, activation_fn, device):
    """Loads a saved encoder, in eval mode."""
    model = FlexibleEncoder(input_dim, encoding_dim, num_layers, dropout_rate, activation_fn)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def load_decoder_flx(model_path, encoding_dim, output_dim, num_layers, dropout_rate, activation_fn, device):
    """Loads a saved decoder, in eval mode."""
    decoder = FlexibleDecoder(encoding_dim, output_dim, num_layers, dropout_rate, activation_fn)
    decoder.load_state_dict(torch.load(model_path, map_location=device))
    decoder.to(device)
    decoder.eval()
    return decoder


def create_feature_mask(batch_size, num_features, mask_fraction):
    '''
    Create a mask for features, where different samples in the same batch can have different masked features.
    True = masked (the caller fills the masked entries).
    '''
    masks = torch.zeros(batch_size, num_features, dtype=torch.bool)
    num_masked_features = int(num_features * mask_fraction)
    for i in range(batch_size):
        masked_indices = torch.randperm(num_features)[:num_masked_features]
        masks[i, masked_indices] = True
    return masks


def prepare_data(data, split_ratio=0.9, batch_size=128):
    """Seeded split into training and validation (split_ratio of the samples for training), and their data loaders."""
    dataset = TensorDataset(data)

    # Determine sizes of training and validation sets
    train_size = int(split_ratio * len(dataset))
    val_size = len(dataset) - train_size

    g = torch.Generator()
    g.manual_seed(seed)

    # Split the dataset
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=g)

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, worker_init_fn=seed_worker, generator=g)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, worker_init_fn=seed_worker, generator=g)
    return train_loader, val_loader


def calc_loss(outputs, targets):
    """
    :param output: The output from the model.
    :param target: The original data.
    """
    loss = F.mse_loss(outputs, targets)
    return loss


def calc_loss_w_nans(outputs, targets):
    """
    MSE over the entries where the target is not NaN.
    :param output: The output from the model.
    :param target: The original data.
    """
    mask = ~torch.isnan(targets)
    return F.mse_loss(outputs[mask], targets[mask])

def calc_ev_with_nans(outputs, targets, return_all=False):
    """Explained variance per feature (column), ignoring NaNs; features with 20 or fewer valid values are skipped.
    Returns the mean over features, or the list of per-feature values if return_all."""
    # Ensure inputs are numpy arrays
    outputs = np.array(outputs)
    targets = np.array(targets)

    # Initialize a list to store the EVs for each feature
    evs = []

    # Iterate over each feature (column)
    for feature_idx in range(outputs.shape[1]):
        # Extract the current feature from both outputs and targets
        feature_outputs = outputs[:, feature_idx]
        feature_targets = targets[:, feature_idx]

        # Remove NaN values
        valid_mask = ~np.isnan(feature_outputs) & ~np.isnan(feature_targets)
        feature_outputs_valid = feature_outputs[valid_mask]
        feature_targets_valid = feature_targets[valid_mask]

        # Calculate and store the EV for this feature if there are enough valid values
        if len(feature_outputs_valid) > 20:
            ev = explained_variance_score(feature_targets_valid, feature_outputs_valid)
            evs.append(ev)

    print(f"done calculating EVs. len:{len(evs)}. nans:{np.isnan(evs).sum()}. nanmean:{np.nanmean(evs):.3g}. mean:{np.mean(evs):.3g}.")
    if return_all:
        print(f"returning all EVs:\n{evs}")
        return evs

    # Calculate the average EV across all features
    avg_ev = np.mean(evs) if evs else 0.0  # Avoid division by zero if evs is empty
    return avg_ev

def calc_corrs_w_nans(outputs, targets, return_all=False):
    """Pearson correlation per feature (column), ignoring NaNs; features with 20 or fewer valid values, or a NaN
    correlation, are skipped. Returns the mean over features, or the list of per-feature values if return_all."""
    # Ensure inputs are numpy arrays
    outputs = np.array(outputs)
    targets = np.array(targets)

    # Initialize a list to store the correlations for each feature
    corrs = []

    # Iterate over each feature (column)
    for feature_idx in range(outputs.shape[1]):
        # Extract the current feature from both outputs and targets
        feature_outputs = outputs[:, feature_idx]
        feature_targets = targets[:, feature_idx]

        # Remove NaN values
        valid_mask = ~np.isnan(feature_outputs) & ~np.isnan(feature_targets)
        feature_outputs_valid = feature_outputs[valid_mask]
        feature_targets_valid = feature_targets[valid_mask]

        # Calculate and store the correlation for this feature if there are enough valid values
        if len(feature_outputs_valid) > 20:
            corr, _ = pearsonr(feature_targets_valid, feature_outputs_valid)
            if not np.isnan(corr):
                corrs.append(corr)

    if return_all:
        return corrs

    # Calculate the average correlation across all features
    avg_corr = np.mean(corrs) if corrs else 0.0  # Avoid division by zero if corrs is empty
    return avg_corr



def train_autoencoder(model, train_loader, val_loader, num_epochs, learning_rate, is_masking,
                      mask_fraction=None, mask_value=None):
    """Adam training for num_epochs. With is_masking, the loss and the validation statistics are computed on the masked
    entries only; otherwise on all entries. Returns the model, the per-epoch losses and explained variances, and the
    final model's validation explained variance and correlation per species and over all (flattened) entries."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses = []
    val_losses = []
    train_exvars = []  # for storing explained variances in training
    val_exvars = []  # for storing explained variances in validation

    print("starting to train")

    for epoch in range(num_epochs):   ### TRAIN
        model.train()
        train_loss = 0
        train_exvar = 0
        for inputs in train_loader:
            inputs = inputs[0].to(device)
            if is_masking:
                assert ((mask_fraction is not None) and (mask_value is not None))
                masks = create_feature_mask(inputs.size(0), inputs.size(1), mask_fraction).to(device)
                masked_inputs = torch.where(masks, torch.full_like(inputs, mask_value), inputs)

                outputs = model(masked_inputs)
                loss = calc_loss(outputs[masks], inputs[masks])
            else:
                outputs = model(inputs)
                loss = calc_loss(outputs, inputs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            if is_masking:
                exvar = np.nan  # the training explained variance is not computed for masked training
            else:
                exvar = explained_variance_score(inputs.cpu().numpy(), outputs.detach().cpu().numpy())
            train_exvar += exvar

        train_loss /= len(train_loader)
        train_exvar /= len(train_loader)
        train_losses.append(train_loss)
        train_exvars.append(train_exvar)

        #### Validation loop
        model.eval()
        all_val_inputs = []
        all_val_outputs = []
        with torch.no_grad():   ### validation
            for inputs in val_loader:
                inputs = inputs[0].to(device)
                if is_masking:
                    masks = create_feature_mask(inputs.size(0), inputs.size(1), mask_fraction).to(device)
                    masked_inputs = torch.where(masks, torch.full_like(inputs, mask_value), inputs)
                    outputs = model(masked_inputs)
                    ## Replace non-masked inputs with NaNs, so EV is only calculated on the masked ones
                    nan_inputs = torch.where(masks, inputs, torch.full_like(inputs, float('nan')))
                    nan_outputs = torch.where(masks, outputs, torch.full_like(outputs, float('nan')))
                    all_val_inputs.append(nan_inputs)
                    all_val_outputs.append(nan_outputs)
                else:
                    outputs = model(inputs)
                    all_val_inputs.append(inputs)
                    all_val_outputs.append(outputs)

        # Concatenate all validation inputs and outputs
        assert len(all_val_inputs) == len(all_val_outputs)
        all_val_inputs = torch.cat(all_val_inputs, dim=0)
        all_val_outputs = torch.cat(all_val_outputs, dim=0)

        if is_masking:
            val_loss = calc_loss_w_nans(all_val_outputs, all_val_inputs)
            val_exvar = calc_ev_with_nans(all_val_outputs.cpu().numpy(), all_val_inputs.cpu().numpy())
        else:
            val_loss = calc_loss(all_val_outputs, all_val_inputs)
            val_exvar = explained_variance_score(all_val_inputs.cpu().numpy(), all_val_outputs.cpu().numpy())

        val_losses.append(val_loss.item())
        val_exvars.append(val_exvar)

        print('Epoch [{}/{}], Train Loss: {:.4f}, Val Loss: {:.4f}, Train ExVar: {:.4f}, Val ExVar: {:.4f}'
              .format(epoch+1, num_epochs, train_loss, val_loss, train_exvar, val_exvar))

    #### for the final model, calculate validation ev and correlation per feature
    evs_all_features = calc_ev_with_nans(all_val_outputs.cpu().numpy(), all_val_inputs.cpu().numpy(), return_all=True)
    corrs_all_features = calc_corrs_w_nans(all_val_outputs.cpu().numpy(), all_val_inputs.cpu().numpy(), return_all=True)

    ### calculate the flattened results EV
    all_val_outputs_np = all_val_outputs.cpu().numpy().flatten()
    all_val_inputs_np = all_val_inputs.cpu().numpy().flatten()
    non_nan_indices = ~np.isnan(all_val_outputs_np) & ~np.isnan(all_val_inputs_np)
    flattened_ev = explained_variance_score(all_val_inputs_np[non_nan_indices], all_val_outputs_np[non_nan_indices])

    return model, train_losses, val_losses, train_exvars, val_exvars, evs_all_features, corrs_all_features, flattened_ev


def plot_all(train_losses, val_losses, train_exvar, val_exvar, all_features_exvars, corrs_all_features, flattened_ev,
             plot_name_path, val_epochs=None):
    """Training figure: losses and validation explained variance per epoch, and histograms of the final model's
    per-species validation explained variance and Pearson correlation."""
    # Create proper x-axes
    train_epochs = range(len(train_losses))
    if val_epochs is None:
        val_epochs = range(len(val_losses))  # validation after every epoch

    fig = plt.figure(figsize=(12, 8))
    gs = gridspec.GridSpec(2, 2, hspace=.3)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    fs = 8

    # First subplot: Loss and Explained Variance over epochs
    ax1.plot(train_epochs, train_losses, label='Train Loss', color='brown')
    ax1.plot(val_epochs, val_losses, label='Val Loss', color='salmon')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss', color='brown')
    ax1.tick_params(axis='y', labelcolor='brown')
    ax1.legend(loc='upper left')

    ax1_2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis
    ax1_2.plot(val_epochs, val_exvar, label='Val Ex. Var.', color='teal')
    ax1_2.set_ylabel('Explained Variance', color='teal')
    ax1_2.set_ylim(0, np.max(val_exvar))
    ax1_2.tick_params(axis='y', labelcolor='teal')
    ax1_2.legend(loc='upper right')
    ax1.set_title(f'final EV: {val_exvar[-1]:.3g}, final Loss: {val_losses[-1]:.3g}\n'
                  f'flattened EV: {flattened_ev:.3g}', fontsize=fs)

    # Second subplot: Histogram of feature-wise explained variances
    ax2.hist(all_features_exvars, bins=30, color='purple', alpha=0.4)
    ax2.set_title(f'Species-wise EV - mean: {np.mean(all_features_exvars):.3g}, std: {np.std(all_features_exvars):.3g}, N: {len(all_features_exvars)}',
                  fontsize=fs)
    ax2.set_xlabel('Explained Variance')
    ax2.set_ylabel('Frequency')

    # Third subplot: Histogram of feature-wise pearsons
    corrs_all_features = np.array(corrs_all_features)
    if (len(corrs_all_features)) > 0 and (np.isnan(corrs_all_features).sum() < len(corrs_all_features)):
        if np.isnan(corrs_all_features).sum() > 0:
            corrs_all_features = corrs_all_features[~np.isnan(corrs_all_features)]

        ax3.hist(corrs_all_features, bins=30, color='purple', alpha=0.4)
        ax3.set_title(f'Species-wise correlation - mean: {np.mean(corrs_all_features):.3g}, std: {np.std(corrs_all_features):.3g}, N: {len(corrs_all_features)}',
                      fontsize=fs)
        ax3.set_xlabel('Pearson r')
        ax3.set_ylabel('Frequency')

    plt.savefig(plot_name_path, dpi=300, bbox_inches='tight')


def process_results(model, train_losses, val_losses, train_exvars, val_exvars, final_val_evs_all_feats, corrs_all_features, flattened_ev, plot_name):
    """Saves the training figure and the encoder and decoder weights, named by plot_name."""
    plot_all(train_losses, val_losses, train_exvars, val_exvars, final_val_evs_all_feats, corrs_all_features,
             flattened_ev, MASKING_DIR.joinpath(plot_name + '_perform.png'))

    # Save the model
    save_model(model.encoder, path=MASKING_MODELS_DIR.joinpath(plot_name+'_encoder.ckpt'))
    save_model(model.decoder, path=MASKING_MODELS_DIR.joinpath(plot_name+'_decoder.ckpt'))


def save_model(model, path):
    # Save the model
    torch.save(model.state_dict(), path)


# The paper's three masked autoencoders. Shared settings: input log10(relative abundance) + 2 of the 902 species of the
# pretraining table, one layer of 1024 dimensions, lr 0.0005, mask value -2, loss on the masked entries.
# experiment_masking names a model 'J_<table>_..._mf<mask %>_mv-2_NM' from these settings. The 10% and 30% models
# were trained in a hyperparameter search and saved without the 'J_' prefix
# ('10K_D2_Lifeline_deep_bf500_90d_..._mf10_mv-2_NM', '..._mf30_mv-2_NM'); the 70% model has it.
PRETRAINING_TABLE_NAME = '10K_D2_Lifeline_deep_bf500_full_mb.csv'
_SHARED = {'train_mb_data_name': PRETRAINING_TABLE_NAME, 'do_log': True, 'do_norm': False, 'min_zero': False, 'move_by': 2,
           'encoding_dim': 1024, 'learning_rate': 0.0005, 'num_layers': 1, 'mask_value': -2, 'is_masking': True}
PAPER_MODELS = {
    'mask-AE(10%)': {**_SHARED, 'mask_fraction': 0.1, 'activation_fn_name': 'mish', 'dropout_rate': 0.10, 'num_epochs': 350, 'batch_size': 256},
    'mask-AE(30%)': {**_SHARED, 'mask_fraction': 0.3, 'activation_fn_name': 'GELU', 'dropout_rate': 0.25, 'num_epochs': 350, 'batch_size': 256},
    'mask-AE(70%)': {**_SHARED, 'mask_fraction': 0.7, 'activation_fn_name': 'mish', 'dropout_rate': 0.10, 'num_epochs': 300, 'batch_size': 512},
}   # batch_size enters only the model name (the data loaders use 128; see experiment_masking)


def experiment_ae(config):
    """Trains and saves a vanilla (non-masked) autoencoder. config['batch_size'] enters only the model name: the data
    loaders use prepare_data's default batch size (128)."""
    print("doing AE")
    set_global_env()

    train_mb_data_p = DATA_DIR.joinpath(config['train_mb_data_name'])
    df = pd.read_csv(train_mb_data_p, index_col=0)
    print(df.shape)

    df = mb_data_preprocessing(df, min_zero=config["min_zero"], do_log=config['do_log'], do_norm=config['do_norm'], move_by=config['move_by'])

    data = torch.tensor(df.values, dtype=torch.float32)  # convert the DataFrame to a PyTorch tensor

    input_dim = data.shape[1]
    activation_fn = activation_fn_dict[config['activation_fn_name']]

    # Prepare data
    train_loader, val_loader = prepare_data(data)

    # Initialize the model
    autoencoder = FlexibleAutoencoder(input_dim, config['encoding_dim'], config['num_layers'], config['dropout_rate'], activation_fn).to(device)

    # Train the model
    (autoencoder, train_losses, val_losses, train_exvars, val_exvars, final_val_evs_all_feats,
     corrs_all_features, flattened_ev) = train_autoencoder(autoencoder, train_loader, val_loader, config['num_epochs'],
                                                           config['learning_rate'], is_masking=False)

    # Process results and save model
    cohorts = config['train_mb_data_name'].split('_bf')[0]
    cohort_filter = f"bf{config['train_mb_data_name'].split('_bf')[1].split('_')[0]}"
    preprocess_name = f'min{0 if config["min_zero"] else "0001"}_log10{"" if config["do_norm"] else "Un"}Normed{"_Plus" + str(config["move_by"]) if config["move_by"] != 0 else ""}'
    architecture = (f'dim{config["encoding_dim"]}_lr{config["learning_rate"]}_bs{config["batch_size"]}_'
                    f'e{config["num_epochs"]}_MSE_DO{int(100*config["dropout_rate"])}_{config["num_layers"]}Ls_'
                    f'{config["activation_fn_name"]}_BN')
    model_type = "AE_"
    plot_name = f'{cohorts}_{cohort_filter}_90d_{model_type}_{preprocess_name}_{architecture}'

    process_results(autoencoder, train_losses, val_losses, train_exvars, val_exvars, final_val_evs_all_feats, corrs_all_features, flattened_ev, plot_name)


def experiment_masking(config):
    """Trains and saves a masked autoencoder. config['batch_size'] enters only the model name: the data loaders use
    prepare_data's default batch size (128)."""
    print("doing masking")
    set_global_env()

    train_mb_data_p = DATA_DIR.joinpath(config['train_mb_data_name'])
    df = pd.read_csv(train_mb_data_p, index_col=0)
    print(df.shape)

    df = mb_data_preprocessing(df, min_zero=config['min_zero'], do_log=config['do_log'], do_norm=config['do_norm'], move_by=config['move_by'])

    data = torch.tensor(df.values, dtype=torch.float32)  # convert the DataFrame to a PyTorch tensor

    input_dim = data.shape[1]
    activation_fn = activation_fn_dict[config['activation_fn_name']]

    # Prepare data
    train_loader, val_loader = prepare_data(data)

    # Initialize the model
    autoencoder = FlexibleAutoencoder(input_dim, config['encoding_dim'], config['num_layers'], config['dropout_rate'], activation_fn).to(device)

    # Train the model
    is_masking = True
    (autoencoder, train_losses, val_losses, train_exvars, val_exvars, final_val_evs_all_feats,
     corrs_all_features, flattened_ev) = train_autoencoder(autoencoder, train_loader, val_loader, config['num_epochs'],
                                                           config['learning_rate'], is_masking,
                                                           config['mask_fraction'], config['mask_value'])

    # Process results and save model
    cohorts = config['train_mb_data_name'].split('_bf')[0]
    cohort_filter = f"bf{config['train_mb_data_name'].split('_bf')[1].split('_')[0]}"
    preprocess_name = f'min{0 if config["min_zero"] else "0001"}_log10{"" if config["do_norm"] else "Un"}Normed{"_Plus" + str(config["move_by"]) if config["move_by"] != 0 else ""}'
    architecture = (f'dim{config["encoding_dim"]}_lr{config["learning_rate"]}_bs{config["batch_size"]}_'
                    f'e{config["num_epochs"]}_MSE_DO{int(100*config["dropout_rate"])}_{config["num_layers"]}Ls_'
                    f'{config["activation_fn_name"]}_BN_lossMasked')
    masking_name = f'mask_mf{int(100*config["mask_fraction"])}_mv{config["mask_value"]}_NM'
    plot_name = f'J_{cohorts}_{cohort_filter}_90d_{preprocess_name}_{architecture}_{masking_name}'

    process_results(autoencoder, train_losses, val_losses, train_exvars, val_exvars, final_val_evs_all_feats, corrs_all_features, flattened_ev, plot_name)



if __name__ == '__main__':
    sethandlers(file_dir=config.log_dir)
    os.chdir(JOBS_DIR)
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'

    # one queue job per model
    with config.qp(jobname='maskAE', q=['himem7.q'], _trds_def=20, _mem_def='40G', _tryrerun=False, max_r=300) as q:
        q.startpermanentrun()
        waiton = [q.method(experiment_masking, (hyperparameters,)) for hyperparameters in PAPER_MODELS.values()]
        q.wait(waiton)
