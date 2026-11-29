"""Masked transformer: tokenisation, model, training.

The paper uses one model: species-specific quantile tokens ('Squantiles', 10 bins per species), 30% of the species
masked, MSE regression on the masked entries (one linear head per species), 2 encoder layers, embedding 256, 16 heads,
feed-forward 512, dropout 0.10, Adam lr 0.001, batch size 256, 260 epochs. The representations are taken from the
checkpoint saved after epoch 260 (see extract_representations.py).
"""
import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, random_split

from LabData import config_global as config
from LabData.DataAnalyses.MicrobiomeModelling.utils import mb_data_preprocessing
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.CreateRepresentation.autoencoder import create_feature_mask, \
    seed_worker, calc_ev_with_nans, calc_corrs_w_nans, set_global_env, plot_all

BASE_DIR = Path(config.analyses_base_dir).joinpath('10K_MicrobiomeModelling')
DATA_DIR = BASE_DIR.joinpath('DATA')
TRANSFORMER_DIR = BASE_DIR.joinpath('Transformer')
TRANSFORMER_MODELS_DIR = TRANSFORMER_DIR.joinpath('Models')
TRANSFORMER_MODELS_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed = 42


class TransformerModel(nn.Module):
    def __init__(self, n_species, n_bins, embd_d, n_heads, n_layers, dropout, dim_feedforward):
        super(TransformerModel, self).__init__()
        self.embd_d = embd_d
        self.n_layers = n_layers
        self.n_heads = n_heads

        # token=0 for mask, and then n_bins tokens per species
        self.embeddings = nn.Embedding((n_species * n_bins) + 1, embd_d)
        self.transformer = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=embd_d, nhead=n_heads, dropout=dropout,
                                                                            dim_feedforward=dim_feedforward),
                                                 num_layers=n_layers)
        # one regression head per species
        self.decoders = nn.ModuleList([
            nn.Linear(embd_d, 1) for _ in range(n_species)
        ])

    def forward(self, tokens):
        embedded_data = self.embeddings(tokens)  # (batch_s, n_spc, embd_d)

        ##### The transformer model in PyTorch expects the input in the format (n_spec, batch_size, embedding_dim),
        ## but the typical input format for neural networks is (batch_size, n_spec, embedding_dim).
        transformer_output = self.transformer(embedded_data.permute(1, 0, 2))  # (n_spec, batch_s, embd_d)

        ### one decoder (head) per species
        species_logits = []
        for i, decoder in enumerate(self.decoders):
            species_transformer_output = transformer_output[i, :, :]  # (batch_s, embd_d)
            species_output = decoder(species_transformer_output)  # (batch_s, 1)
            species_logits.append(species_output)

        # Stack the outputs of all species
        logits = torch.stack(species_logits, dim=1).squeeze(-1)  # (batch_s, n_spec)

        return logits


def tokenize_data_species_quantiles(data, n_bins, existing_bins=None):
    """Tokenise log10 relative abundances (undetected = -4) with bins computed per species.

    Bin boundaries of a species: -4, the quantiles of its detected values (> -4) at np.linspace(0, 1, n_bins - 1)[:-1],
    and 0. torch.bucketize then gives n_bins values per species, the first for undetected. Species i gets tokens
    i * n_bins + 1 ... (i + 1) * n_bins; token 0 is reserved for the mask. existing_bins (from a checkpoint) reuses
    previously computed boundaries. Returns the tokens and the boundaries (n_species x n_bins).
    """
    tokens = torch.zeros_like(data, dtype=torch.long)

    if existing_bins is not None:
        bins_per_species = existing_bins
    else:
        bins_per_species = []
        for i in range(data.shape[1]):  # Iterate over each species
            species_data = data[:, i].cpu().numpy()
            non_zero_species = species_data[species_data > -4]
            # Calculate quantiles for non-zero values of this species
            if len(non_zero_species) > 0:  # Ensure there are non-minimal values
                quantiles = np.quantile(non_zero_species, np.linspace(0, 1, num=n_bins - 1)[:-1])
            else:
                quantiles = np.array([])
            # Include the minimal value bin and ensure the upper boundary is included
            species_bins = np.concatenate([[-4], quantiles, [0]])
            species_bins_tensor = torch.tensor(species_bins, dtype=torch.float32, device=data.device)
            bins_per_species.append(species_bins_tensor)
        bins_per_species = torch.stack(bins_per_species)

    for i in range(data.shape[1]):  # Iterate over each species
        species_data = data[:, i]
        species_tokens = torch.bucketize(species_data, bins_per_species[i]) + (i * n_bins)
        species_tokens = species_tokens + 1  # to reserve "0" for "mask"
        tokens[:, i] = species_tokens

    return tokens, bins_per_species


tokenize_functions = {
    'Squantiles': tokenize_data_species_quantiles,
}


def prepare_data(data, n_bins, batch_size, tokenize_data_f, split_ratio=0.9, existing_bins=None):
    if existing_bins is not None:
        tokens, bins = tokenize_data_f(data, n_bins, existing_bins)
    else:
        tokens, bins = tokenize_data_f(data, n_bins)

    dataset = TensorDataset(tokens, data)  # Include original data for loss calculation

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
    return train_loader, val_loader, bins


# Save a checkpoint function
def save_checkpoint(model, optimizer, epoch, train_losses, val_losses, val_exvars, bins, path, is_latest=False):
    filename = f"{path}_epoch{epoch}.ckpt" if not is_latest else f"{path}_latest.ckpt"
    save_dict = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_exvars': val_exvars,
        'bins': bins,
    }

    torch.save(save_dict, filename)

# Load a checkpoint function
def load_checkpoint(model, optimizer, path):
    if torch.cuda.is_available():
        checkpoint = torch.load(path)
    else:
        checkpoint = torch.load(path, map_location=torch.device('cpu'))

    if model:
        model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    bins = checkpoint.get('bins', None)
    return checkpoint['epoch'], checkpoint['train_losses'], checkpoint['val_losses'], checkpoint['val_exvars'], bins


def train_transformer(model, train_loader, val_loader, learning_rate, bins, mask_fraction, checkpoint_dir, model_name,
                      num_epochs, start_epoch=0, train_losses=None, val_losses=None, val_exvars=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    # Lists to store metrics for each epoch
    train_losses = train_losses or []
    val_losses = val_losses or []
    val_exvars = val_exvars or []
    val_interval = 5

    if start_epoch > 0:
        print(f'Continuing training from epoch {start_epoch + 1}')

    checkpoint_path = os.path.join(checkpoint_dir, model_name)

    for epoch in range(start_epoch, num_epochs):
        model.train()
        train_loss = 0
        for tokens, original_data in train_loader:
            tokens = tokens.to(device)
            original_data = original_data.to(device)

            # Masking
            mask_indices = create_feature_mask(tokens.size(0), tokens.size(1), mask_fraction).to(device)
            masked_tokens = tokens.clone()
            masked_tokens[mask_indices] = 0  # 0 is the mask token

            # Forward pass
            logits = model(masked_tokens)

            loss = criterion(logits[mask_indices], original_data[mask_indices])  ### loss only on masked

            train_loss += loss.item()

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_loss /= len(train_loader)
        print(f"epoch{epoch}, train_loss:{train_loss}")
        train_losses.append(train_loss)

        # Validate only at intervals
        if ((epoch < 10) or (epoch % val_interval == 0)):
            val_loss, val_exvar, _, _ = validate_transformer(
                model, val_loader, criterion, device, mask_fraction
            )

            # Store validation metrics with their epochs
            val_losses.append((epoch, val_loss))
            val_exvars.append((epoch, val_exvar))

            print(f'Model: {model_name}\n'
                  f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {train_loss:.4f}, '
                  f'Val Loss: {val_loss:.4f}, Val ExVar: {val_exvar:.4f}')

        # Save a unique checkpoint every 20 epochs
        if (epoch + 1) % 20 == 0:
            save_checkpoint(model, optimizer, epoch + 1, train_losses, val_losses, val_exvars, bins, checkpoint_path)

        # Save the latest checkpoint every epoch
        save_checkpoint(model, optimizer, epoch + 1, train_losses, val_losses, val_exvars, bins, checkpoint_path, is_latest=True)

        # Evaluate and plot every 20 epochs (and each of the first 10)
        if (epoch < 10) or ((epoch + 1) % 20 == 0):
            _, _, all_val_inputs, all_val_outputs = validate_transformer(model, val_loader, criterion, device, mask_fraction)
            evs_all_features = calc_ev_with_nans(all_val_outputs, all_val_inputs, return_all=True)
            corrs_all_features = calc_corrs_w_nans(all_val_outputs, all_val_inputs, return_all=True)

            # Extract epochs and values for plotting
            val_epochs, val_loss_values = zip(*val_losses) if val_losses else ([], [])
            val_exvar_epochs, val_exvar_values = zip(*val_exvars) if val_exvars else ([], [])
            # plots
            plot_name = f"{model_name}_epoch{epoch+1}"
            plot_all(train_losses, list(val_loss_values), [], list(val_exvar_values), evs_all_features, corrs_all_features, np.nan,
                     os.path.join(TRANSFORMER_DIR, plot_name + '_performance.png'), val_epochs=val_epochs)
            print(f"Evaluated and plotted performance at epoch {epoch + 1}")


    # In the training loop, after all epochs:
    _, _, all_val_inputs, all_val_outputs = validate_transformer(model, val_loader, criterion, device, mask_fraction)
    evs_all_features = calc_ev_with_nans(all_val_outputs, all_val_inputs, return_all=True)
    corrs_all_features = calc_corrs_w_nans(all_val_outputs, all_val_inputs, return_all=True)

    # Extract epochs and values for plotting
    val_epochs, val_loss_values = zip(*val_losses) if val_losses else ([], [])
    val_exvar_epochs, val_exvar_values = zip(*val_exvars) if val_exvars else ([], [])
    # plots
    plot_name = f"{model_name}_epoch{epoch + 1}_final"
    plot_all(train_losses, list(val_loss_values), [], list(val_exvar_values), evs_all_features, corrs_all_features, np.nan,
             os.path.join(TRANSFORMER_DIR, plot_name + '_performance.png'), val_epochs=val_epochs)
    print("Done training and final evaluation.")


def validate_transformer(model, val_loader, criterion, device, mask_fraction):
    model.eval()
    val_loss = 0
    all_val_inputs = []
    all_val_outputs = []

    with torch.no_grad():
        for tokens, original_data in val_loader:
            tokens = tokens.to(device)
            original_data = original_data.to(device)

            # Masking
            mask_indices = create_feature_mask(tokens.size(0), tokens.size(1), mask_fraction).to(device)
            masked_tokens = tokens.clone()
            masked_tokens[mask_indices] = 0  # 0 is the mask token

            # Forward pass
            logits = model(masked_tokens)

            loss = criterion(logits[mask_indices], original_data[mask_indices])
            predicted_values = logits

            val_loss += loss.item()

            # Replace non-masked tokens with NaNs for evaluation
            nan_originals = torch.where(mask_indices, original_data, torch.full_like(original_data, float('nan')))
            nan_predictions = torch.where(mask_indices, predicted_values, torch.full_like(predicted_values, float('nan')))

            all_val_inputs.append(nan_originals.cpu().numpy())
            all_val_outputs.append(nan_predictions.cpu().numpy())

    val_loss /= len(val_loader)
    all_val_inputs = np.concatenate(all_val_inputs)
    all_val_outputs = np.concatenate(all_val_outputs)
    val_exvar = calc_ev_with_nans(all_val_outputs, all_val_inputs)

    return val_loss, val_exvar, all_val_inputs, all_val_outputs


def run_training(hyperparameters):
    """Train a masked transformer on DATA_DIR/<input_data_name> (log10 relative abundances). If the model's '_latest'
    checkpoint exists, its weights, loss history and bins are restored and training continues from its epoch (the
    optimizer state is not restored). Checkpoints go to TRANSFORMER_MODELS_DIR."""
    # Unpack hyperparameters
    n_bins = hyperparameters['n_bins']
    embd_d = hyperparameters['embd_d']
    n_heads = hyperparameters['n_heads']
    n_layers = hyperparameters['n_layers']
    dropout_rate = hyperparameters['dropout_rate']
    num_epochs = hyperparameters['num_epochs']
    batch_size = hyperparameters['batch_size']
    learning_rate = hyperparameters['learning_rate']
    mask_fraction = hyperparameters['mask_fraction']
    tokenization_f_name = hyperparameters['tokenize_data_function']
    tokenize_data_function = tokenize_functions[tokenization_f_name]
    dim_feedforward = hyperparameters['dim_feedforward']
    input_data_name = hyperparameters['input_data_name']

    train_mb_data_p = DATA_DIR.joinpath(input_data_name)
    set_global_env()

    ### name model
    cohorts = input_data_name.split('_bf')[0]
    cohort_filter = f"bf{input_data_name.split('_bf')[1].split('_')[0]}"
    preprocess_name = f"log10"
    masking_name = f"mf{int(100 * mask_fraction)}"
    loss = 'MSE'
    approach = 'reg'
    # The "e100" in the name is fixed text; the number of epochs trained is num_epochs.
    architecture = f"tr_{approach}_lr{learning_rate}_bs{batch_size}_e{100}_{loss}_DO{int(100 * dropout_rate)}_Ls{n_layers}_nH{n_heads}_lossOnMasked"
    model_name = f"{cohorts}_{cohort_filter}_{preprocess_name}_dim{embd_d}_bins{n_bins}{tokenization_f_name}_{architecture}_FF{dim_feedforward}_{masking_name}"

    # Load and preprocess data
    df = pd.read_csv(train_mb_data_p, index_col=0)
    df = mb_data_preprocessing(df, min_zero=False, do_log=True, do_norm=False, move_by=0)
    data = torch.tensor(df.values, dtype=torch.float32)

    n_species = data.shape[1]  # Number of columns in the data

    # Initialize the model
    model = TransformerModel(n_species, n_bins, embd_d, n_heads=n_heads, n_layers=n_layers, dropout=dropout_rate,
                             dim_feedforward=dim_feedforward).to(device)

    # Check if there's a checkpoint to load
    latest_checkpoint_path = os.path.join(TRANSFORMER_MODELS_DIR, f"{model_name}_latest.ckpt")
    loaded_bins = None
    start_epoch = 0
    train_losses, val_losses, val_exvars = [], [], []

    if os.path.exists(latest_checkpoint_path):
        # Load checkpoint
        start_epoch, train_losses, val_losses, val_exvars, loaded_bins = load_checkpoint(model, None, latest_checkpoint_path)
        print(f"Resuming training from epoch {start_epoch + 1}")

    # Prepare data loaders
    train_loader, val_loader, bins = prepare_data(data, n_bins=n_bins, batch_size=batch_size,
                                                  tokenize_data_f=tokenize_data_function,
                                                  existing_bins=loaded_bins)

    # Train the model
    train_transformer(model, train_loader, val_loader, learning_rate, bins, mask_fraction, TRANSFORMER_MODELS_DIR,
                      model_name, num_epochs, start_epoch, train_losses, val_losses, val_exvars)
    print(f"done training")
    return


def experiment_transformer(input_data_name):
    """Train the paper's masked transformer (30% masking, 'Squantiles' tokenisation)."""
    hyperparameters = {
        'n_bins': 10,
        'embd_d': 256,
        'n_heads': 16,
        'n_layers': 2,
        'dropout_rate': 0.1,
        'num_epochs': 260,
        'batch_size': 256,
        'learning_rate': 0.001,
        'mask_fraction': 0.3,
        'tokenize_data_function': 'Squantiles',
        'dim_feedforward': 512,
        'input_data_name': input_data_name,
    }

    run_training(hyperparameters)


if __name__ == '__main__':
    input_data_name = "10K_D2_Lifeline_deep_bf500_full_mb.csv"
    experiment_transformer(input_data_name)
