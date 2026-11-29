"""
Embed gut-microbiome samples with the pretrained MBEmbed encoder (masked autoencoder, 30% masking).

Input: a table of species relative abundances, samples as rows and species as columns. Columns are either the genome
IDs of the WIS reference set (Leviatan et al., Nat Commun 2022; column rep_id of model/model_species_reference.csv,
e.g. Rep_693), which reproduces the training input, or species names (column species_name), which is approximate.
Include each sample's full species profile: abundances are rescaled to proportions per sample before the detection
threshold is applied, so proportions or percentages both work.
Output: a table of 1,024-dimensional embeddings, one row per sample.

Usage:
    python embed_new_samples.py your_abundances.csv sample_embeddings.csv
or from Python:
    from embed_new_samples import get_sample_representations
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

MODEL_DIR = Path(__file__).resolve().parent.joinpath('model')
MODEL_PATH = MODEL_DIR.joinpath('mae30_encoder_weights.pt')
SPECIES_REFERENCE_PATH = MODEL_DIR.joinpath('model_species_reference.csv')

DETECTION_THRESHOLD = 1e-4   # abundances below it count as undetected and are set to it
INPUT_SHIFT = 2              # model input: log10(relative abundance) + 2
N_SPECIES = 902
EMBEDDING_DIM = 1024


class Encoder(nn.Module):
    """The encoder of the masked autoencoder: linear layer, batch normalisation, GELU, dropout (inactive in eval mode)."""

    def __init__(self, n_species=N_SPECIES, embedding_dim=EMBEDDING_DIM, dropout=0.25):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(n_species, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.model(x)


def load_model(model_path=MODEL_PATH, device='cpu'):
    """Load the pretrained encoder in evaluation mode."""
    model = Encoder()
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model


def load_species_reference(reference_path=SPECIES_REFERENCE_PATH):
    """The model's genomes, in input order: their IDs in the WIS reference set, their species names, and whether each
    receives the abundance of its name. Some names belong to several genomes of the model (e.g. 'Faecalibacterium
    prausnitzii', 'unknown'); with input by name, a name's value goes to the genome detected in most training samples
    (receives_name_abundance = 1) and the name's other genomes are left undetected."""
    species_ref = pd.read_csv(reference_path).sort_values('order')
    return (species_ref['rep_id'].tolist(), species_ref['species_name'].tolist(),
            species_ref['receives_name_abundance'].astype(bool).tolist())


def arrange_input(input_samples_df, species_reference_path=SPECIES_REFERENCE_PATH):
    """
    Prepare samples as the model's training data were prepared:
    1. rescale each sample to proportions (sum 1 over all its species);
    2. abundances below the detection threshold (1e-4) count as undetected (0);
    3. keep the model's genomes, in its order, matched by genome ID (rep_id) if the columns are IDs, otherwise by
       species name; genomes absent from the input are undetected; with names, a name shared by several genomes of
       the model gives its abundance to one of them (see load_species_reference);
    4. rescale the model's species to sum 1 per sample;
    5. undetected -> 1e-4, then log10, then +2 (values from -2 to 2).
    Returns the model input as a tensor and as a DataFrame.
    """
    rep_ids, species_names, receives_name_abundance = load_species_reference(species_reference_path)

    input_df = input_samples_df.astype(float)
    if (input_df < 0).any().any() or input_df.isna().any().any():
        raise ValueError('Abundances must be non-negative numbers without missing values.')
    totals = input_df.sum(axis=1)
    if (totals == 0).any():
        raise ValueError(f'{(totals == 0).sum()} samples have no detected species.')
    input_df = input_df.div(totals, axis=0)
    input_df = input_df.mask(input_df < DETECTION_THRESHOLD, 0.0)

    by_id = len(set(input_df.columns) & set(rep_ids)) >= len(set(input_df.columns) & set(species_names))
    if by_id:
        expected, receives = rep_ids, [True] * len(rep_ids)
        kind = 'genome IDs (rep_id)'
    else:
        expected, receives = species_names, receives_name_abundance
        kind = 'species names (approximate; genome IDs reproduce the training input)'
    overlap = set(input_df.columns) & set(expected)
    n_expected = len(set(expected))
    print(f'{input_df.shape[0]} samples; matching by {kind}: {len(overlap)} of the model\'s {n_expected} found in the '
          f'input; {input_df.shape[1] - len(overlap)} input columns not used by the model.')
    if len(overlap) < 0.5 * n_expected:
        print('WARNING: less than half of the model\'s species were found. Check that the column names match '
              'model_species_reference.csv.')

    aligned = {}
    for i, (key, gets_value) in enumerate(zip(expected, receives)):
        aligned[i] = input_df[key] if (gets_value and key in input_df.columns) else 0.0
    aligned_df = pd.DataFrame(aligned, index=input_df.index)
    aligned_df.columns = rep_ids

    model_totals = aligned_df.sum(axis=1)
    if (model_totals == 0).any():
        raise ValueError(f'{(model_totals == 0).sum()} samples have none of the model\'s species.')
    aligned_df = aligned_df.div(model_totals, axis=0)

    processed_df = np.log10(aligned_df.replace(0.0, DETECTION_THRESHOLD)) + INPUT_SHIFT
    return torch.tensor(processed_df.values, dtype=torch.float32), processed_df


def embed_samples(preprocessed_samples, preprocessed_df, model, device='cpu', batch_size=1024):
    """Encoder output for each sample, as a DataFrame indexed by sample."""
    outputs = []
    with torch.no_grad():
        for start in range(0, len(preprocessed_samples), batch_size):
            batch = preprocessed_samples[start:start + batch_size].to(device)
            outputs.append(model(batch).cpu().numpy())
    representations = np.concatenate(outputs)
    return pd.DataFrame(representations, index=preprocessed_df.index,
                        columns=[f'embedding_{i}' for i in range(representations.shape[1])])


def get_sample_representations(input_samples_df, output_path=None, model_path=MODEL_PATH,
                               species_reference_path=SPECIES_REFERENCE_PATH, device='cpu'):
    """Embed the samples of input_samples_df (samples x species); save to output_path (CSV) if given."""
    model = load_model(model_path, device)
    preprocessed_tensor, preprocessed_df = arrange_input(input_samples_df, species_reference_path)
    embeddings = embed_samples(preprocessed_tensor, preprocessed_df, model, device)
    if output_path is not None:
        embeddings.to_csv(output_path)
        print(f'Embeddings of {len(embeddings)} samples saved to {output_path}')
    return embeddings


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Embed gut-microbiome samples with the pretrained MBEmbed encoder.')
    parser.add_argument('input_csv', help='species relative abundances: samples as rows, species as columns (genome '
                                          'IDs or species names), sample IDs in the first column')
    parser.add_argument('output_csv', help='where to save the embeddings')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    get_sample_representations(pd.read_csv(args.input_csv, index_col=0), args.output_csv, device=args.device)
