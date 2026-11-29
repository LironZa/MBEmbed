"""
The data tables of the paper, built from the lab's data loaders (internal to the lab).

Cohorts: 10K (10_IL, the Human Phenotype Project), D2 (DayTwo: 1000_IL and 1000_US) and Lifeline_deep (32_NE, the
Dutch Microbiome Project).

1. Species tables (build_species_tables): per cohort, species-level relative abundances of one gut-microbiome sample
   per participant (the earliest), participants aged 10-99, Genotek collection kits only (except Lifeline_deep).
   Species are those detected (relative abundance > 1e-4) in at least 500 10_IL samples ("bf500": 902 species); the
   other cohorts are loaded with the same species. Undetected values are set to the detection floor 1e-4 after the
   abundances of the kept species are renormalised to sum to 1. Outputs, in DATA_DIR:
     <cohort>_bf500_full_mb.csv, <cohort>_bf500_full_mb_metadata.csv               (one cohort)
     10K_D2_Lifeline_deep_bf500_full_mb.csv, ..._full_mb_metadata.csv              (the pretraining table: all cohorts)
2. Phenotypes (add_10K_phenotypes, add_bmi): the metadata of each cohort plus the phenotypes used in the paper.
   10_IL: BMI, visceral adipose tissue mass (DXA), proton-pump inhibitor use at baseline, hyperlipidemia and fatty
   liver disease at baseline. DayTwo: BMI. Lifeline_deep: BMI from the cohort's own metadata. Age and sex come with the
   microbiome metadata. Outputs: <cohort>_bf500_ex_feats_full_mb_metadata.csv
3. One metadata file for all cohorts (combine_ex_metadata_files): 10K_D2_Lifeline_deep_bf500_ex_feats_full_mb_metadata.csv

Then exclude_invalid_d2_ages.py (1000_IL participants with an invalid questionnaire date) and
pretraining_split.py (the masked autoencoders' 90/10 training / validation split).

Usage, from the repository root:
    python -m LabData.DataAnalyses.MicrobiomeModelling.data_handling
"""
from pathlib import Path

import pandas as pd

from LabData import config_global as config
from LabData.DataAnalyses.TenK_Trajectories.utils import get_baseline_medications
from LabData.DataLoaders.SubjectLoader import SubjectLoader
from LabData.DataLoaders.GutMBLoader import GutMBLoader
from LabData.DataLoaders.BodyMeasuresLoader import BodyMeasuresLoader
from LabData.DataLoaders.DEXALoader import DEXALoader
from LabData.DataLoaders.Medications10KLoader import Medications10KLoader
from LabData.DataLoaders.MedicalConditionLoader import MedicalConditionLoader

BASE_DIR = Path(config.analyses_base_dir).joinpath('10K_MicrobiomeModelling')
DATA_DIR = BASE_DIR.joinpath('DATA')
COHORTS = ['10K', 'D2', 'Lifeline_deep']
MIN_SAMPLES_PRESENT = 500   # a species is kept if detected in at least this many 10_IL samples
DETECTION_FLOOR = 1e-4


def save_data(df, name, suffix=''):
    df.to_csv(DATA_DIR.joinpath(f'{name}{suffix}.csv'))


def load_mb_data(cohorts, min_col_present=MIN_SAMPLES_PRESENT, col_ids=None):
    """Species relative abundances of one sample per participant (the earliest), participants aged 10-99.
    Species: those with value > 1e-4 in at least min_col_present samples, or the given col_ids."""
    subjects_dl = SubjectLoader()
    subjects_data = subjects_dl.get_data(groupby_reg='first', study_ids=cohorts, min_age=10, max_age=99)
    subjects_df = subjects_data.df

    mb_dl = GutMBLoader()
    genotek_vals = [1]  # Genotek collection kits only
    if cohorts == ['Lifeline_deep']:  # the Dutch cohort does not use Genotek kits
        genotek_vals = None
    if col_ids is not None:
        mb_data = mb_dl.get_data('segal_species', subjects_df=subjects_df, study_ids=cohorts,
                                 groupby_reg='first', genotek_vals=genotek_vals, col_names_as_ids=True,
                                 col_ids=col_ids, min_col_val=DETECTION_FLOOR, take_log=False)
    else:
        mb_data = mb_dl.get_data('segal_species', subjects_df=subjects_df, study_ids=cohorts,
                                 groupby_reg='first', genotek_vals=genotek_vals, col_names_as_ids=True,
                                 min_col_present=min_col_present, min_col_val=DETECTION_FLOOR, take_log=False)

    print(f'loaded mb data for {cohorts}, size={mb_data.df.shape}')

    # renormalise the kept species to sum to 1; undetected values stay at the detection floor
    mb_data.df = mb_data.df.replace(to_replace=DETECTION_FLOOR, value=0)
    mb_data.df = mb_data.df.div(mb_data.df.sum(axis=1), axis=0)
    mb_data.df = mb_data.df.replace(to_replace=0, value=DETECTION_FLOOR)
    return mb_data


def build_cohort_table(cohort_name, min_col_present, col_ids=None):
    """One cohort's species table and its metadata, saved as <cohort>_bf<min_col_present>_full_mb[_metadata].csv."""
    if col_ids is not None:
        mb_data = load_mb_data([cohort_name], col_ids=col_ids)
    else:
        mb_data = load_mb_data([cohort_name], min_col_present=min_col_present)
    data_name = f'{cohort_name}_bf{min_col_present}'
    save_data(mb_data.df, data_name, '_full_mb')
    save_data(mb_data.df_metadata, data_name, '_full_mb_metadata')
    return mb_data.df, mb_data.df_metadata


def build_species_tables(cohorts=COHORTS, min_col_present=MIN_SAMPLES_PRESENT):
    """The species are selected in 10K (10_IL); the other cohorts are loaded with the same species. Saves each
    cohort's table and the table of all cohorts together (the pretraining table)."""
    data, metadata = build_cohort_table('10K', min_col_present)
    species_10k = data.columns.tolist()
    tables, metadatas = [data], [metadata]
    for cohort_name in cohorts:
        if cohort_name == '10K':
            continue
        data, metadata = build_cohort_table(cohort_name, min_col_present, col_ids=species_10k)
        tables.append(data)
        metadatas.append(metadata)
    files_name = f'{"_".join(cohorts)}_bf{min_col_present}'
    full = pd.concat(tables)
    save_data(full, files_name, '_full_mb')
    save_data(pd.concat(metadatas), files_name, '_full_mb_metadata')
    print(f'done combining {len(cohorts)} cohorts. Full data shape {full.shape}.')


def add_10K_phenotypes(f_basename):
    """10_IL: BMI, VAT mass (DXA), PPI use at baseline, and hyperlipidemia and fatty liver disease at baseline."""
    full_mt = pd.read_csv(DATA_DIR.joinpath(f'{f_basename}_full_mb_metadata.csv'))
    reg_ids = list(full_mt['RegistrationCode'].values)
    assert len(set(reg_ids)) == len(reg_ids)
    subjects_dl = SubjectLoader()
    subjects_data = subjects_dl.get_data(groupby_reg='first', study_ids=['10K'], reg_ids=reg_ids)
    subjects_df = subjects_data.df
    # BMI
    bmi_df = BodyMeasuresLoader().get_data(subjects_df=subjects_df, groupby_reg='first', cols=['bmi']).df
    # VAT mass (DXA)
    dexa_df = DEXALoader().get_data(subjects_df=subjects_df, groupby_reg='first', cols=['total_scan_vat_mass']).df

    # proton-pump inhibitors (ATC A02BC) at baseline
    meds_loader = Medications10KLoader()
    meds_loader.get_data()  # loads the medication metadata that filter_by_atc_or_icd uses
    baseline_medications_loader = get_baseline_medications(reg_ids)
    bl_meds_data = meds_loader.filter_by_atc_or_icd(df=baseline_medications_loader.df, atc_starts_with_list=["A02BC"], use_expanded=True)
    bl_meds_df = bl_meds_data.droplevel('medication').rename(columns={'Start': 'is_PPI'}).astype(int)
    meds_df = bl_meds_df.groupby('RegistrationCode').max()

    # medical conditions at baseline
    cond_loader = MedicalConditionLoader()
    cond_data = cond_loader.get_high_level(subjects_df=subjects_df, research_stage='baseline')
    diseases_l = ['Hyperlipidemia', 'Fatty Liver Disease']
    one_hot_diseases = pd.get_dummies(cond_data.df['Disease']).reset_index().set_index('RegistrationCode')
    diseases = one_hot_diseases.groupby('RegistrationCode').max()[diseases_l]
    diseases.columns = ['is_' + col for col in diseases.columns]

    mt_df = full_mt.set_index('RegistrationCode')
    for extra_df in [bmi_df, dexa_df]:
        mt_df = mt_df.merge(extra_df.droplevel('Date'), how='left', left_index=True, right_index=True)
    mt_df = mt_df.merge(meds_df, how='left', left_index=True, right_index=True)
    mt_df['is_PPI'] = mt_df['is_PPI'].fillna(0)
    mt_df = mt_df.merge(diseases, how='left', left_index=True, right_index=True)
    for col in diseases_l:
        mt_df['is_' + col] = mt_df['is_' + col].fillna(0)
    mt_df.to_csv(DATA_DIR.joinpath(f'{f_basename}_ex_feats_full_mb_metadata.csv'))


def add_bmi(cohort, f_basename):
    """DayTwo: BMI from the body-measures loader. Lifeline_deep: BMI from the cohort's metadata (column ANTHRO.BMI)."""
    full_mt = pd.read_csv(DATA_DIR.joinpath(f'{f_basename}_full_mb_metadata.csv'))
    reg_ids = list(full_mt['RegistrationCode'].values)
    assert len(set(reg_ids)) == len(reg_ids)
    mt_df = full_mt.set_index('RegistrationCode')
    if cohort == 'D2':
        subjects_df = SubjectLoader().get_data(groupby_reg='first', study_ids=[cohort], reg_ids=reg_ids).df
        bmi_df = BodyMeasuresLoader().get_data(subjects_df=subjects_df, groupby_reg='first', cols=['bmi']).df
        mt_df = mt_df.merge(bmi_df.droplevel('Date'), how='left', left_index=True, right_index=True)
    elif cohort == 'Lifeline_deep':
        mt_df = mt_df.rename(columns={'ANTHRO.BMI': 'bmi'})
    mt_df.to_csv(DATA_DIR.joinpath(f'{f_basename}_ex_feats_full_mb_metadata.csv'))


def combine_ex_metadata_files(file_paths: list, output_path: Path):
    """Concatenate the cohorts' metadata files (rows = samples) into one."""
    combined_df = pd.read_csv(file_paths[0], index_col='SampleName', low_memory=False)
    for file_path in file_paths[1:]:
        df = pd.read_csv(file_path, index_col='SampleName', low_memory=False)
        overlap = combined_df.index.intersection(df.index)
        if len(overlap) > 0:
            print(f"Warning: Found {len(overlap)} overlapping indices!")
        combined_df = pd.concat([combined_df, df], axis=0)
    combined_df.to_csv(output_path)
    print(f"Saved combined metadata to: {output_path} {combined_df.shape}")
    print(combined_df[['bmi', 'StudyTypeID', 'country']].dropna().groupby(['StudyTypeID', 'country']).size())
    return combined_df


if __name__ == '__main__':
    build_species_tables()
    add_10K_phenotypes(f_basename='10K_bf500')
    add_bmi(cohort='D2', f_basename='D2_bf500')
    add_bmi(cohort='Lifeline_deep', f_basename='Lifeline_deep_bf500')
    combine_ex_metadata_files([DATA_DIR.joinpath(f'{cohort}_bf500_ex_feats_full_mb_metadata.csv') for cohort in COHORTS],
                              DATA_DIR.joinpath('10K_D2_Lifeline_deep_bf500_ex_feats_full_mb_metadata.csv'))
