"""
Baselines: PCA and the centred log-ratio (CLR) transform, from the 902-species table of the masked autoencoders.

  pca - input as the masked AE: log10(RA) + 2. Fitted (centred, no scaling) on the masked AE's 76,827 training
        samples; number of components = the smallest that explains 99% of the variance (all 902 would only rotate
        the data). Applied to all samples.
        Output: Representations/Baselines/PCA_var99.csv (samples x components) and PCA_var99_model.npz (mean,
        components, explained variance ratio, species), so the projection can be reapplied.
  clr - nothing is fitted. Per sample: CLR(x)_i = ln(x_i) - mean_j ln(x_j) = ln(x_i / geometric mean of the sample),
        over the 902 species. Relative abundances are compositional (they sum to 1); log-ratios remove that
        constraint. The table's detection floor (1e-4 for undetected species) serves as the pseudocount. Unlike a
        log transform of each species on its own, CLR subtracts a per-sample value, so it can change what a tree
        model learns.
        Output: Representations/Baselines/CLR.csv (samples x 902 species).

Usage, from the repository root:
    python -m LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.Baselines.pca_clr pca|clr
"""
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.Baselines import common

VARIANCE_EXPLAINED = 0.99


def pca_representation(table):
    """The PCA representation of all samples and the fitted PCA."""
    x = np.log10(table.values) + common.INPUT_SHIFT
    pca = PCA(n_components=VARIANCE_EXPLAINED, svd_solver='full').fit(x[common.masked_ae_training_samples(table)])
    representation = pd.DataFrame(pca.transform(x), index=table.index,
                                  columns=[f'PC{i + 1}' for i in range(pca.n_components_)])
    return representation, pca


def clr_representation(table):
    assert (table.values >= common.DETECTION_FLOOR).all(), 'zeros or values below the detection floor'
    log_table = np.log(table)
    return log_table.sub(log_table.mean(axis=1), axis=0)


def main(method):
    table = common.load_species_table()
    if method == 'pca':
        path = common.output_path('PCA_var99')
        representation, pca = pca_representation(table)
        representation.to_csv(path)
        np.savez(path.with_name('PCA_var99_model.npz'), mean=pca.mean_, components=pca.components_,
                 explained_variance_ratio=pca.explained_variance_ratio_, species=np.array(table.columns))
        print(f'{pca.n_components_} components explain {pca.explained_variance_ratio_.sum():.4f} of the variance; saved {path}')
    elif method == 'clr':
        path = common.output_path('CLR')
        representation = clr_representation(table)
        representation.to_csv(path)
        print(f'saved {path} {representation.shape}')
    else:
        raise ValueError(f'unknown method {method!r}: pca or clr')


if __name__ == '__main__':
    main(sys.argv[1])
