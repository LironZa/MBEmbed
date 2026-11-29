"""
Pretraining without 10_IL ('HPP' in code and file names): is 10_IL in-distribution for the 30% masked autoencoder
trained without it (train_and_embed.py)? Compared with the paper's 30% encoder on the same samples.

Encoders: 'paper' = the paper's 30% model (pretrained on all cohorts); 'no-HPP' = the same model trained without 10_IL.
Sample sets:
  - 10_IL, all 11,084 samples                 (no-HPP: all unseen; paper: 90% seen in training)
  - 10_IL, held out of the paper's pretraining (1,126 samples unseen by both encoders: the like-for-like comparison)
  - the no-HPP model's own internal validation split (7,428 samples of the other cohorts)
  - each other pretraining cohort, 500 random samples (reference)
Statistics per encoder and sample set:
  - batch-norm distance: median over latent units of |set mean of the first linear layer - BN running mean| / running SD
  - unmasked reconstruction MSE (input as used for embedding)
  - masked reconstruction, as on the training figures: 30% of species masked, mean species explained variance (EV),
    masked loss and flattened EV; mean of 5 mask draws, computed with the training code's own functions
Species EV depends on the variance within each set, so compare encoders within a row, not rows.
Output: manuscript_outputs.LEAVE_HPP_OUT_DIR/in_distribution_check.{csv,md}

Usage, from the repository root:
    python -m LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.LeaveHPPOut.distribution_check
"""
import contextlib
import io

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import explained_variance_score

from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction import manuscript_outputs
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.CreateRepresentation.autoencoder import (
    activation_fn_dict, load_encoder_flx, load_decoder_flx, create_feature_mask,
    calc_ev_with_nans, calc_loss_w_nans)
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.CreateRepresentation.pretraining_split import (
    recreate_split, PRETRAINING_TABLE, PRETRAINING_METADATA)
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.LeaveHPPOut.train_and_embed import (
    MODEL_NAME as NO_HPP_MODEL, NO_HPP_TABLE_NAME)

DATA_DIR = manuscript_outputs.BASE_DIR.joinpath('DATA')
MODELS_DIR = manuscript_outputs.BASE_DIR.joinpath('Masking_sweep', 'Models')
OUTPUT = manuscript_outputs.LEAVE_HPP_OUT_DIR.joinpath('in_distribution_check')
PAPER_MODEL = '10K_D2_Lifeline_deep_bf500_90d_min0001_log10UnNormed_Plus2_dim1024_lr0.0005_bs256_e350_MSE_DO25_1Ls_GELU_BN_lossMasked_mask_mf30_mv-2_NM'
ENCODERS = {'paper': PAPER_MODEL, 'no-HPP': NO_HPP_MODEL}  # both: GELU, dropout 0.25, 1 layer, 1,024 dimensions
MASK_FRACTION, MASK_VALUE, N_MASK_DRAWS, REFERENCE_N, SEED = 0.3, -2.0, 5, 500, 42


def load(model_name):
    act = activation_fn_dict['GELU']
    encoder = load_encoder_flx(MODELS_DIR / f'{model_name}_encoder.ckpt', 902, 1024, 1, .25, act, 'cpu')
    decoder = load_decoder_flx(MODELS_DIR / f'{model_name}_decoder.ckpt', 1024, 902, 1, .25, act, 'cpu')
    return encoder, decoder


def sample_sets():
    """name -> relative-abundance table (902 species, pretraining column order)."""
    table = pd.read_csv(PRETRAINING_TABLE, index_col=0)
    meta = pd.read_csv(PRETRAINING_METADATA, index_col='SampleName', low_memory=False).reindex(table.index)
    cohort = meta['StudyTypeID'].astype('Int64').astype(str) + '_' + meta['country'].astype(str)
    paper_validation = recreate_split(len(table))
    no_hpp_table = pd.read_csv(DATA_DIR / NO_HPP_TABLE_NAME, index_col=0)
    assert list(no_hpp_table.columns) == list(table.columns)

    sets = {'HPP, all': table[(cohort == '10_IL').values],
            'HPP, held out of the paper pretraining': table[(cohort == '10_IL').values & paper_validation],
            "no-HPP model's own validation split": no_hpp_table[recreate_split(len(no_hpp_table))]}
    for c in sorted(set(cohort) - {'10_IL'}):
        members = table[(cohort == c).values]
        sets[f'{c}, {REFERENCE_N} random'] = members.sample(REFERENCE_N, random_state=SEED)
    return sets


def masked_reconstruction(encoder, decoder, x, seed):
    """The validation statistics of autoencoder.train_autoencoder, computed with its own functions: mask 30% of the
    species with -2, reconstruct, and score only the masked entries."""
    torch.manual_seed(seed)
    mask = create_feature_mask(len(x), x.shape[1], MASK_FRACTION)
    with torch.no_grad():
        outputs = decoder(encoder(torch.where(mask, torch.full_like(x, MASK_VALUE), x)))
    nan_inputs = torch.where(mask, x, torch.full_like(x, float('nan')))
    nan_outputs = torch.where(mask, outputs, torch.full_like(outputs, float('nan')))
    with contextlib.redirect_stdout(io.StringIO()):   # the functions print every value
        species_ev = calc_ev_with_nans(nan_outputs.numpy(), nan_inputs.numpy(), return_all=True)
    flat_out, flat_in = nan_outputs.numpy().flatten(), nan_inputs.numpy().flatten()
    scored = ~np.isnan(flat_out)
    return {'masked: mean species EV': np.mean(species_ev), 'masked: loss': calc_loss_w_nans(nan_outputs, nan_inputs).item(),
            'masked: flattened EV': explained_variance_score(flat_in[scored], flat_out[scored])}


def statistics(encoder, decoder, values):
    x = torch.tensor(np.log10(values) + 2, dtype=torch.float32)  # training preprocessing
    linear, batch_norm = encoder.model[0], encoder.model[1]
    with torch.no_grad():
        distance = ((linear(x).mean(0) - batch_norm.running_mean) / batch_norm.running_var.sqrt()).abs()
        unmasked_mse = ((decoder(encoder(x)) - x) ** 2).mean().item()
    masked = pd.DataFrame([masked_reconstruction(encoder, decoder, x, seed) for seed in range(N_MASK_DRAWS)]).mean()
    return {'BN distance (SD), median': distance.median().item(), 'unmasked recon. MSE': unmasked_mse, **masked.to_dict()}


def main():
    for path in (OUTPUT.with_suffix('.csv'), OUTPUT.with_suffix('.md')):
        if path.exists():
            raise FileExistsError(f'{path} already exists, not overwriting')
    sets = sample_sets()
    rows = []
    for label, model_name in ENCODERS.items():
        encoder, decoder = load(model_name)
        for name, table in sets.items():
            rows.append({'sample set': name, 'n': len(table), 'encoder': label, **statistics(encoder, decoder, table.values)})
    result = pd.DataFrame(rows)
    wide = result.pivot(index=['sample set', 'n'], columns='encoder').reindex(list(sets), level=0)
    wide = wide[[(s, e) for s in result.columns[3:] for e in ENCODERS]].round(3)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT.with_suffix('.csv'), index=False)
    OUTPUT.with_suffix('.md').write_text(
        '# Is HPP in-distribution for the 30% masked autoencoder trained without HPP?\n\n'
        f'Made by `leave_10_IL_out/distribution_check.py`. paper = `{PAPER_MODEL}`; no-HPP = `{NO_HPP_MODEL}`.\n'
        f'Input log10(RA)+2. Masked statistics: mask fraction {MASK_FRACTION}, mean of {N_MASK_DRAWS} mask draws, training-code functions.\n'
        'Species EV depends on the variance within each set: compare encoders within a row, not rows.\n\n'
        + wide.to_markdown() + '\n')
    pd.set_option('display.width', 250)
    print(wide.to_string())


if __name__ == '__main__':
    main()
