"""
Baseline MGM, step 1 of 2: MGM's input, made from the same 902-species table as the masked autoencoders.
Runs in the analysis environment (needs GutMBLoader). Step 2, the embedding, is mgm_embed.py (MGM's own environment).

MGM (github.com/HUST-NingKang-Lab/MGM, pretrained on MGnify) reads a genus table with names 'g__<genus>' and keeps
only genera in its vocabulary (9,665 NCBI-style names). Our species carry GTDB names. Steps:
  1. undetected (the 1e-4 floor) -> 0
  2. species -> genus: the GTDB genus of each species, from GutMBLoader's column metadata of segal_species
  3. GTDB suffix stripped (Ruminococcus_D -> Ruminococcus): GTDB splits of an NCBI genus map back to it.
     Done BEFORE summing, so the splits of one genus are merged.
  4. species summed within each genus; columns named 'g__<genus>'
Not done here (MGM's own preprocessing does it): dropping genera outside its vocabulary, renormalising, z-scoring.
Coverage of MGM's vocabulary is reported (share of each sample's abundance in genera MGM knows).
Output: Representations/Baselines/MGM_input_genus.csv (samples x genera) and MGM_input_species_to_genus.csv (the mapping).

Usage, from the repository root:
    python -m LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.Baselines.mgm_input <MGM phylogeny.csv>
(phylogeny.csv = MGM's vocabulary, mgm/resources/phylogeny.csv in the MGM package)
"""
import re
import sys

import pandas as pd

from LabData.DataLoaders.GutMBLoader import GutMBLoader
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.Baselines import common


def species_to_genus(species_ids):
    """Our species IDs (Rep_<n>) -> GTDB genus, from the loader's column metadata (read only)."""
    metadata = GutMBLoader().get_data('segal_species', study_ids=['10K'], groupby_reg='first').df_columns_metadata
    genus = metadata.set_index('Unnamed: 0')['genus']   # 'Unnamed: 0' holds the Rep_<n> IDs used in our tables
    mapping = genus.reindex(species_ids)
    assert mapping.notna().all(), f'{mapping.isna().sum()} species without a genus in the loader metadata'
    return mapping


def without_gtdb_suffix(name):
    return re.sub(r'_[A-Z]+$', '', name)


def main(phylogeny_path):
    path = common.output_path('MGM_input_genus')
    table = common.load_species_table()
    abundance = table.mask(table <= common.DETECTION_FLOOR, 0)                                   # step 1
    mapping = species_to_genus(table.columns).to_frame('GTDB genus')                            # step 2
    mapping['MGM genus'] = 'g__' + mapping['GTDB genus'].map(without_gtdb_suffix)               # step 3
    genus_table = abundance.T.groupby(mapping['MGM genus'].values).sum().T                      # step 4

    vocabulary = set(pd.read_csv(phylogeny_path, index_col=0).index)
    mapping['in MGM vocabulary'] = mapping['MGM genus'].isin(vocabulary)
    known = genus_table.columns.isin(vocabulary)
    share = genus_table.loc[:, known].sum(axis=1) / genus_table.sum(axis=1)
    print(f'{table.shape[1]} species -> {genus_table.shape[1]} genera; {known.sum()} in MGM vocabulary '
          f'({mapping["in MGM vocabulary"].sum()} species). Share of sample abundance in known genera: '
          f'mean {share.mean():.3f}, median {share.median():.3f}, 10th percentile {share.quantile(.1):.3f}; '
          f'samples with nothing MGM knows: {(share == 0).sum()}')
    genus_table.to_csv(path)
    mapping.to_csv(path.with_name('MGM_input_species_to_genus.csv'))
    print(f'saved {path} {genus_table.shape}')


if __name__ == '__main__':
    main(sys.argv[1])
