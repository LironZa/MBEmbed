"""
Sample embeddings (representations) of the pretrained models used in the paper:
the three masked autoencoders (encoder output, input log10(RA) + 2) and the masked transformer (mean, max and
mean-and-max pooling of the encoder output over species).
"""
import pandas as pd
import numpy as np
from pathlib import Path
import torch

from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.CreateRepresentation.transformer import \
    tokenize_data_species_quantiles, TransformerModel, load_checkpoint
from LabData.DataAnalyses.MicrobiomeModelling.utils import mb_data_preprocessing
from LabData import config_global as config
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.CreateRepresentation.autoencoder import activation_fn_dict, \
    load_encoder_flx

BASE_DIR = Path(config.analyses_base_dir).joinpath('10K_MicrobiomeModelling')
DATA_DIR = BASE_DIR.joinpath('DATA')
REPS_DIR = BASE_DIR.joinpath('Representations', '10K_D2_LLD_2024')
REPS_DIR.mkdir(exist_ok=True, parents=True)

# The masked-AE models of the paper: label -> (pretrained model name, activation, dropout rate).
# In the names, "Plus2" is the input shift used in training (log10(RA) + 2) and "mv-2" is the mask value.
PAPER_MAE_MODELS = {
    'mask-AE(10%)': ("10K_D2_Lifeline_deep_bf500_90d_min0001_log10UnNormed_Plus2_dim1024_lr0.0005_bs256_"
                     "e350_MSE_DO10_1Ls_mish_BN_lossMasked_mask_mf10_mv-2_NM", 'mish', .1),
    'mask-AE(30%)': ("10K_D2_Lifeline_deep_bf500_90d_min0001_log10UnNormed_Plus2_dim1024_lr0.0005_bs256_"
                     "e350_MSE_DO25_1Ls_GELU_BN_lossMasked_mask_mf30_mv-2_NM", 'GELU', .25),
    'mask-AE(70%)': ("J_10K_D2_Lifeline_deep_bf500_90d_min0001_log10UnNormed_Plus2_dim1024_lr0.0005_bs512_"
                     "e300_MSE_DO10_1Ls_mish_BN_lossMasked_mask_mf70_mv-2_NM", 'mish', .1),
}
PUBLIC_MAE30_MODEL_PATH = BASE_DIR.joinpath('BU - main MAE models', 'mae30_encoder_full.pkl')  # the 30% encoder saved as a full pickle (its weights: model/mae30_encoder_weights.pt)

# The masked transformer of the paper (trained 260 epochs; "e100" in the name is not the number of epochs)
TRANSFORMER_MODELS_DIR = BASE_DIR.joinpath('Transformer', 'Models')
PAPER_TRANSFORMER_CHECKPOINT = TRANSFORMER_MODELS_DIR.joinpath(
    "10K_D2_Lifeline_deep_bf500_"
    "log10_dim256_bins10Squantiles_tr_reg_lr0.001_bs256_e100_MSE_DO10_Ls2_nH16_lossOnMasked_FF512_mf30_epoch260.ckpt")
PAPER_TRANSFORMER_HYPERPARAMS = {
    'n_bins': 10,
    'embd_d': 256,
    'n_heads': 16,
    'n_layers': 2,
    'dropout_rate': 0.1,
    'dim_feedforward': 512,
}


def MAE_representations(pretrained_model_name, activation_fn_name, dropout_rate, input_shift=2,
                        input_dim=902, encoding_dim=1024, num_layers=1, check_against_public_model=False,
                        mb_data_path=None, output_dir=None):
    """
    Generate and save representations from a pre-trained masked-AE encoder.

    input_shift: value added to log10(RA) before the encoder; must equal the shift used in training (+2 for all paper
        models, "Plus2" in their names). The output file carries it in its name: '<model name>__embInputPlus2.csv'.
    check_against_public_model: for the 30% model, also verify the result against the encoder published on GitHub.
    mb_data_path: relative-abundance table to embed (samples x the 902 species, in the pretraining column order).
        Default: the pretraining table.
    output_dir: where to save. Default: REPS_DIR (the representations of the pretraining samples).
    """
    assert input_shift >= 0, 'the output file name supports non-negative input shifts only'
    shift_tag = f"Plus{input_shift}"
    output_dir = REPS_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir.joinpath(f'{pretrained_model_name}__embInput{shift_tag}.csv')
    if output_path.exists():
        raise FileExistsError(f'{output_path} already exists, not overwriting')

    encoder_path = BASE_DIR.joinpath('Masking_sweep', 'Models', pretrained_model_name + '_encoder.ckpt')
    device = "cpu"
    model = load_encoder_flx(encoder_path, input_dim, encoding_dim, num_layers, dropout_rate,
                             activation_fn_dict[activation_fn_name], device)

    # load mb data (the pretraining table: all cohorts, relative abundances with 1e-4 as the detection floor)
    pretraining_table = DATA_DIR.joinpath('10K_D2_Lifeline_deep_bf500_full_mb.csv')
    mb_df = pd.read_csv(pretraining_table if mb_data_path is None else mb_data_path, index_col=0)
    # the encoder's weights are tied to the species order of the pretraining table
    assert list(mb_df.columns) == list(pd.read_csv(pretraining_table, index_col=0, nrows=1).columns), \
        'species columns differ from the pretraining table (set or order)'

    # pre-process exactly as in training (autoencoder.py): log10, then add input_shift (+2).
    # undetected species must be at the detection floor (1e-4), not 0: log10(0) would give -inf
    assert (mb_df.values >= 1e-4 * (1 - 1e-9)).all(), 'values below the 1e-4 detection floor (zeros?) in the input table'
    X = mb_data_preprocessing(mb_df, min_zero=False, do_log=True, do_norm=False, move_by=input_shift)

    # Convert data to tensor
    X_tensor = torch.FloatTensor(X.values).to(device)

    # Generate representations
    with torch.no_grad():
        representations = model(X_tensor)
        representations = representations.cpu().numpy()

    if check_against_public_model:
        # Independent check: the 30% encoder saved as a full pickle, with the preprocessing written out (log10, +2).
        # Must give the same embeddings.
        public_model = torch.load(PUBLIC_MAE30_MODEL_PATH, map_location=device)
        public_model.eval()
        check_rows = slice(0, min(100, len(mb_df)))
        public_input = torch.FloatTensor((np.log10(mb_df.values[check_rows]) + 2))
        with torch.no_grad():
            public_representations = public_model(public_input).numpy()
        max_diff = np.abs(public_representations - representations[check_rows]).max()
        assert max_diff < 1e-4, f'Representations differ from the public model path (max diff {max_diff})'
        print(f"Check against the public model passed (max diff {max_diff:.2e})")

    # Create DataFrame with representations
    reps_df = pd.DataFrame(
        representations,
        index=X.index,
        columns=[f'dim_{i}' for i in range(encoding_dim)]
    )

    # Save representations
    reps_df.to_csv(output_path)

    print(f"Representations saved to: {output_path}")
    print(f"Shape of representations: {representations.shape}")
    return


def transformer_representations(
        checkpoint_path,
        model_name=None,
        pooling_strategy='mean',
        mb_data_path='10K_D2_Lifeline_deep_bf500_full_mb.csv',
        output_dir=REPS_DIR,
        hyperparams=None,
        batch_size=1024,
):
    """
    Generate and save representations from a pre-trained transformer model.

    Args:
        checkpoint_path (str or Path): Path to the transformer checkpoint
        model_name (str, optional): Name to use for saving representations.
                                  If None, will be extracted from checkpoint path.
        pooling_strategy (str): Pooling method to use. Options: 'mean', 'max', 'mean_and_max'
        mb_data_path (str or Path): Path to microbiome data, relative to DATA_DIR
        output_dir (Path): Directory to save representations. Default: REPS_DIR
        hyperparams (dict): REQUIRED - Model hyperparameters matching the saved model
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load microbiome data
    mb_df = pd.read_csv(DATA_DIR.joinpath(mb_data_path), index_col=0)
    print(f"Loaded microbiome data with shape: {mb_df.shape}")

    # Preprocess microbiome data
    X = mb_data_preprocessing(mb_df, min_zero=False, do_log=True, do_norm=False, move_by=0)
    data = torch.tensor(X.values, dtype=torch.float32).to(device)
    print(f"Preprocessed data shape: {data.shape}")

    ### Load checkpoint
    checkpoint_path = Path(checkpoint_path)
    if model_name is None:
        model_name = checkpoint_path.stem

    print(f"Loading checkpoint: {checkpoint_path}")

    # Extract model parameters
    n_species = data.shape[1]

    # Require hyperparameters
    if hyperparams is None:
        raise ValueError("Hyperparameters must be provided to match the saved model configuration")

    # Model hyperparameters
    n_bins = hyperparams['n_bins']
    embd_d = hyperparams['embd_d']
    n_heads = hyperparams['n_heads']
    n_layers = hyperparams['n_layers']
    dropout_rate = hyperparams['dropout_rate']
    dim_feedforward = hyperparams['dim_feedforward']

    # Initialize model
    print(f"Initializing transformer with {n_species} species, embedding dim {embd_d}")
    model = TransformerModel(
        n_species=n_species,
        n_bins=n_bins,
        embd_d=embd_d,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout_rate,
        dim_feedforward=dim_feedforward,
    ).to(device)

    # Load model weights and the tokenisation bins saved with the model
    _, _, _, _, bins = load_checkpoint(model, None, checkpoint_path)
    model.eval()

    # Make sure bins (a tensor, n_species x n_bins) are on the same device as the data
    bins = bins.to(device)

    print("Model loaded successfully")

    # Process data in batches
    num_samples = X.shape[0]
    num_batches = (num_samples + batch_size - 1) // batch_size

    print(f"Processing {num_samples} samples in {num_batches} batches of size {batch_size}")

    all_representations = []
    sample_indices = []

    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, num_samples)

        print(f"Processing batch {i + 1}/{num_batches}, samples {start_idx} to {end_idx}")

        # Get batch data
        batch_data = torch.tensor(X.iloc[start_idx:end_idx].values, dtype=torch.float32).to(device)

        # Tokenize batch
        batch_tokens, _ = tokenize_data_species_quantiles(batch_data, n_bins, existing_bins=bins)

        # Generate representations
        with torch.no_grad():
            # Get transformer outputs
            embedded_data = model.embeddings(batch_tokens)
            transformer_output = model.transformer(embedded_data.permute(1, 0, 2))
            transformer_output = transformer_output.permute(1, 0, 2)  # [batch, species, embd_d]

            # Apply specified pooling strategy
            if pooling_strategy == 'mean':
                batch_repr = torch.mean(transformer_output, dim=1).cpu().numpy()
            elif pooling_strategy == 'max':
                batch_repr = torch.max(transformer_output, dim=1)[0].cpu().numpy()
            elif pooling_strategy == 'mean_and_max':
                mean_repr = torch.mean(transformer_output, dim=1)
                max_repr = torch.max(transformer_output, dim=1)[0]
                batch_repr = torch.cat([mean_repr, max_repr], dim=1).cpu().numpy()
            else:
                raise ValueError(f"Unknown pooling strategy: {pooling_strategy}")

        # Store batch representations
        all_representations.append(batch_repr)
        sample_indices.extend(X.index[start_idx:end_idx])

        # Clear GPU cache
        torch.cuda.empty_cache()

    # Combine all batches
    representations = np.vstack(all_representations)

    assert representations.shape[0] == X.shape[0], \
        f"Number of output representations ({representations.shape[0]}) doesn't match input data ({X.shape[0]})"
    assert not np.isnan(representations).any(), "Output representations contain NaN values"

    # Create DataFrame with representations
    encoding_dim = representations.shape[1]
    reps_df = pd.DataFrame(
        representations,
        index=sample_indices,
        columns=[f'dim_{i}' for i in range(encoding_dim)]
    )

    # Save representations
    output_filename = f"{model_name}_{pooling_strategy}_pooling.csv"
    output_path = output_dir.joinpath(output_filename)
    reps_df.to_csv(output_path)

    print(f"Representations saved to: {output_path}")
    print(f"Shape of representations: {representations.shape}")
    return reps_df


if __name__ == '__main__':
    ### Masked autoencoders, input log10(RA) + 2, output: '<model name>__embInputPlus2.csv'
    for label, (model_name, activation_fn_name, dropout_rate) in PAPER_MAE_MODELS.items():
        print(f"\nExtracting representations for {label}")
        MAE_representations(model_name, activation_fn_name, dropout_rate, input_shift=2,
                            check_against_public_model=(label == 'mask-AE(30%)'))

    ### Masked transformer, the three poolings used in the paper
    for pooling in ['mean', 'max', 'mean_and_max']:
        print(f"\nGenerating {pooling} pooled representations...")
        transformer_representations(
            checkpoint_path=PAPER_TRANSFORMER_CHECKPOINT,
            pooling_strategy=pooling,
            output_dir=REPS_DIR,
            hyperparams=PAPER_TRANSFORMER_HYPERPARAMS
        )
