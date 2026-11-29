"""
S7 and S8 Tables: the datasets, and the metadata used for model training.

  A (S7 Table) - one row per dataset: samples (one per participant, the earliest); the masked autoencoder's training / internal
      validation split (pretraining_split.py); inclusion in the pretraining without 10_IL; role in the study; source;
      published sample number and reconciliation; accessibility, access procedure, approvals, reason if not
      accessible; species detected per sample; age, sex, BMI.
  B (S8 Table) - the 10_IL phenotypes of Tables 1-2: participants with the value; mean (SD) or positives (%); PR-AUC of a random
      classifier (Table 1: the prevalence; Table 2: 0.5, because the 100-participant draws take 50 positives and 50
      negatives for both the training and the test set - utils.subsample_dataset).
  C - the cross-cohort analysis (sample sizes given in Methods): participants with age, sex and BMI; the 85 / 15% split of each source cohort.

Counts and statistics are computed from the pretraining metadata (microbiome profiles extracted on 30 June 2024), in
the version used by the cross-cohort analyses: ages of 1000_IL participants with an invalid questionnaire date are
missing (exclude_invalid_d2_ages.py). Sex is coded 1 = male; PR-AUC for sex has male as the positive class.
Published numbers: Rothschild et al. 2022: 30,083 Israel + 3,974 US = 34,057 participants, enrolled January
2017 - January 2020; Gacesa et al. 2022: 8,208 participants, of which 8,204 are in the lab's processed
database (one sample each). Cohorts are labelled as in the paper (10_IL, 32_NE, 1000_IL, 1000_US).
Output: manuscript_outputs.SUPPLEMENTARY_TABLES_DIR/supp_table_datasets_metadata.xlsx (sheets A, B, C) and one CSV per sheet.

Usage, from the repository root:
    python -m LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.SupplementaryTables.supplementary_tables
"""
import math

import pandas as pd

from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction import manuscript_outputs
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.CreateRepresentation.pretraining_split import (
    PRETRAINING_TABLE, PRETRAINING_METADATA, ASSIGNMENT_FILE)

DATA_DIR = manuscript_outputs.BASE_DIR.joinpath('DATA')
OUTPUT = manuscript_outputs.SUPPLEMENTARY_TABLES_DIR.joinpath('supp_table_datasets_metadata')
HPP_PHENOTYPES = DATA_DIR.joinpath('10K_bf500_ex_feats_full_mb_metadata.csv')
# the pretraining metadata with invalid 1000_IL ages missing; the cross-cohort analyses use the same file
METADATA = PRETRAINING_METADATA.with_name(PRETRAINING_METADATA.stem + '_D2invalidAgeMissing.csv')
DETECTION_FLOOR = 1e-4
DMP_IN_LAB_DATABASE = 8204


def mean_sd(values, digits=1):
    values = pd.to_numeric(values, errors='coerce').dropna()
    return f'{values.mean():.{digits}f} ({values.std():.{digits}f})'


def cohort_statistics():
    """Per cohort: counts, split and phenotype statistics of the pretraining samples."""
    table = pd.read_csv(PRETRAINING_TABLE, index_col=0)
    meta = pd.read_csv(METADATA, index_col='SampleName', low_memory=False).reindex(table.index)
    meta['cohort'] = meta['StudyTypeID'].astype(int).astype(str) + '_' + meta['country']
    role = pd.read_csv(ASSIGNMENT_FILE, index_col=0)['pretraining_role'].reindex(table.index)
    detected = (table > DETECTION_FLOOR).sum(axis=1)
    complete = meta[['age', 'gender', 'bmi']].notna().all(axis=1)
    stats = {}
    for cohort, m in meta.groupby('cohort'):
        bmi = pd.to_numeric(m['bmi'], errors='coerce')
        d = detected[m.index]
        stats[cohort] = {
            'n': len(m), 'train': int((role[m.index] == 'train').sum()), 'validation': int((role[m.index] == 'validation').sum()),
            'cross_cohort': int(complete[m.index].sum()),
            'species': f"{d.median():.0f} ({d.quantile(.25):.0f}-{d.quantile(.75):.0f})",
            'age': f"{mean_sd(m['age'])}; range {m['age'].min():.0f}-{m['age'].max():.0f}; n = {m['age'].notna().sum():,}",
            'age_missing': int(m['age'].isna().sum()),
            'sex': f"{100 * m['gender'].mean():.1f}% male; n = {m['gender'].notna().sum():,}",
            'bmi': f"{mean_sd(bmi)}; n = {bmi.notna().sum():,}"}
    return stats


def table_a(s):
    hpp, il, us, ne = s['10_IL'], s['1000_IL'], s['1000_US'], s['32_NE']
    # the only missing ages are the 1000_IL participants with an invalid questionnaire date (exclude_invalid_d2_ages.py)
    assert [x['age_missing'] for x in (hpp, us, ne)] == [0, 0, 0] and il['age_missing'] == 2952
    il = {**il, 'age': f"{il['age']} ({il['age_missing']:,} with an invalid questionnaire date: age missing)"}
    hpp_phenotyped = pd.read_csv(HPP_PHENOTYPES, index_col=0, low_memory=False)
    vat_n = int(hpp_phenotyped['total_scan_vat_mass'].notna().sum())

    def pretraining(x):
        return (f"Pretraining (all representation models): {x['n']:,} ({x['train']:,} in the masked autoencoder's training "
                f"part, {x['validation']:,} in its internal 10% validation set)")

    def common_columns(x):
        return {'Species detected per sample, median (IQR)': x['species'], 'Age, mean (SD), years': x['age'],
                'Sex': x['sex'], 'BMI, mean (SD), kg/m2': x['bmi']}

    rows = [
        {'Dataset': '10_IL',
         'Source / publication': 'Human Phenotype Project, Weizmann Institute of Science, Israel (Zahavi et al. 2023; Reicher et al. 2025)',
         'Samples used (participants)': hpp['n'], "Masked autoencoder: training / internal validation": f"{hpp['train']:,} / {hpp['validation']:,}",
         'In the pretraining without 10_IL': 'no',
         'Role in this study': (pretraining(hpp) + '. Downstream testing: Tables 1-2 and S1-S2 Tables '
                                f"({vat_n:,}-{hpp['n']:,} participants per phenotype); cross-cohort analysis as source and target "
                                f"({hpp['cross_cohort']:,} with age, sex and BMI); pretraining-without-10_IL evaluation; baseline comparisons"),
         'Published sample number and reconciliation': ('Zahavi et al. 2023 analysed gut metagenomes of 7,190 participants, an earlier subset '
                                                        '(deposited at EGA). Reicher et al. 2025 describe the cohort: about 28,000 participants '
                                                        'enrolled, more than 13,000 with a completed initial visit. Used here: all 10_IL '
                                                        'participants with a gut metagenome in the lab database (microbiome profiles '
                                                        'extracted on 30 June 2024), earliest sample each.'),
         'Accessibility': 'Controlled access; individual-level data are not public',
         'Access procedure': ('Raw gut metagenomes with age, sex and BMI of 7,190 participants: European Genome-phenome Archive '
                              '(EGA), study EGAS00001007204, controlled access. The other samples and data are available to '
                              'researchers from universities and other research institutions through the HPP data access portal '
                              '(humanphenotypeproject.org/data-access); bona fide researchers can contact info@pheno.ai for instructions'),
         'Approvals / agreements required': ("Restricted access, in line with the study's institutional review board approval; "
                                             'access is granted for approved research proposals'),
         'If not accessible: reason': 'Not applicable', **common_columns(hpp)},
        {'Dataset': '1000_IL',
         'Source / publication': 'DayTwo consumer microbiome cohort, Israel; protocol and an earlier subset described in Rothschild et al. 2022',
         'Samples used (participants)': il['n'], "Masked autoencoder: training / internal validation": f"{il['train']:,} / {il['validation']:,}",
         'In the pretraining without 10_IL': 'yes',
         'Role in this study': (pretraining(il) + '. Downstream testing: cross-cohort analysis as source and target '
                                f"({il['cross_cohort']:,} with age, sex and BMI); baseline comparison (cross-cohort setting)"),
         'Published sample number and reconciliation': (f"Rothschild et al. 2022 analysed 30,083 Israeli participants, enrolled January 2017 - January 2020. "
                                                        f"{il['n']:,} are used here: the cohort also includes participants who joined after "
                                                        "that study's enrolment period, under the same protocol, collection kit and consent."),
         'Accessibility': 'Not accessible', 'Access procedure': 'No current access mechanism',
         'Approvals / agreements required': 'Not applicable',
         'If not accessible: reason': ("Raw sequencing data cannot be shared because of a privacy clause in the DayTwo informed consent "
                                       '(as stated in Rothschild et al. 2022). That publication directed access requests to DayTwo, which has ceased operations; no '
                                       'successor or current point of contact is known.'),
         **common_columns(il)},
        {'Dataset': '1000_US',
         'Source / publication': 'DayTwo consumer microbiome cohort, United States; as 1000_IL (Rothschild et al. 2022)',
         'Samples used (participants)': us['n'], "Masked autoencoder: training / internal validation": f"{us['train']:,} / {us['validation']:,}",
         'In the pretraining without 10_IL': 'yes',
         'Role in this study': (pretraining(us) + '. Downstream testing: cross-cohort analysis as source and target '
                                f"({us['cross_cohort']:,} with age, sex and BMI); baseline comparison (cross-cohort setting)"),
         'Published sample number and reconciliation': (f"Rothschild et al. 2022 analysed 3,974 US participants, enrolled January 2017 - January 2020. "
                                                        f"{us['n']:,} are used here, as for 1000_IL. 1000_IL and 1000_US together: {il['n'] + us['n']:,} here vs "
                                                        "34,057 in Rothschild et al. 2022."),
         'Accessibility': 'Not accessible', 'Access procedure': 'No current access mechanism',
         'Approvals / agreements required': 'Not applicable', 'If not accessible: reason': 'As for 1000_IL', **common_columns(us)},
        {'Dataset': '32_NE',
         'Source / publication': 'Dutch Microbiome Project (DMP), Lifelines Cohort Study, the Netherlands; Gacesa et al. 2022',
         'Samples used (participants)': ne['n'], "Masked autoencoder: training / internal validation": f"{ne['train']:,} / {ne['validation']:,}",
         'In the pretraining without 10_IL': 'yes',
         'Role in this study': (pretraining(ne) + '. Downstream testing: cross-cohort analysis as source and target '
                                f"({ne['cross_cohort']:,} with age, sex and BMI); baseline comparison (cross-cohort setting)"),
         'Published sample number and reconciliation': (f"Gacesa et al. 2022: 8,208 participants. The lab's processed database holds {DMP_IN_LAB_DATABASE:,} "
                                                        f"(one sample per participant); {ne['n']:,} remain after this study's age criterion "
                                                        f"of 10-99 years ({DMP_IN_LAB_DATABASE - ne['n']} participants aged 8-9 excluded)"),
         'Accessibility': 'Controlled access',
         'Access procedure': ('European Genome-phenome Archive (EGA), study EGAS00001005027 (datasets EGAD00001007027 and '
                              'EGAD00001007501), controlled access through the DMP Data Access Committee (EGAC00001001996): '
                              'online data access form or request to the committee; response within two weeks'),
         'Approvals / agreements required': ('Research use only (the Lifelines informed consent excludes commercial use); DMP data '
                                             'access agreement. Requests from verified academic parties are granted without further '
                                             'review; commercial requests undergo a privacy impact assessment by Lifelines'),
         'If not accessible: reason': 'Not applicable', **common_columns(ne)},
        {'Dataset': 'MGM (pretrained model; third party, baseline only)',
         'Source / publication': 'Zhang et al. 2026; pip package microformer-mgm 0.5.8 (MIT licence), pretrained on 263,302 MGnify samples',
         'Samples used (participants)': 'None (no MGnify data were accessed; the public pretrained weights were applied to our samples)',
         "Masked autoencoder: training / internal validation": 'Not applicable', 'In the pretraining without 10_IL': 'Not applicable',
         'Role in this study': 'Baseline representation in the comparison with other methods',
         'Published sample number and reconciliation': 'Not applicable',
         'Accessibility': 'Public', 'Access procedure': 'pip install microformer-mgm; github.com/HUST-NingKang-Lab/MGM',
         'Approvals / agreements required': 'None (public package)', 'If not accessible: reason': 'Not applicable',
         **{column: 'Not applicable' for column in ['Species detected per sample, median (IQR)', 'Age, mean (SD), years',
                                                    'Sex', 'BMI, mean (SD), kg/m2']}},
    ]
    total = sum(s[c]['n'] for c in ['10_IL', '1000_IL', '1000_US', '32_NE'])
    assert total == 85364, total
    return pd.DataFrame(rows)


def table_b():
    meta = pd.read_csv(HPP_PHENOTYPES, index_col=0, low_memory=False)
    rows = []
    for column, label, unit in [('age', 'Age', 'years'), ('bmi', 'BMI', 'kg/m2'), ('total_scan_vat_mass', 'VAT mass (DXA)', 'g')]:
        values = pd.to_numeric(meta[column], errors='coerce').dropna()
        rows.append({'Phenotype': label, 'Type': 'continuous (Pearson)', 'Participants with value': len(values),
                     'Mean (SD) or positives (%)': f"{mean_sd(values, 1)} {unit}",
                     'Random-classifier PR-AUC, Table 1': '', 'Random-classifier PR-AUC, Table 2': ''})
    for column, label in [('gender', 'Sex (male)'), ('is_PPI', 'PPI use'), ('is_Hyperlipidemia', 'Hyperlipidemia'),
                          ('is_Fatty Liver Disease', 'Fatty liver disease')]:
        values = pd.to_numeric(meta[column], errors='coerce').dropna()
        rows.append({'Phenotype': label, 'Type': 'binary (PR-AUC)', 'Participants with value': len(values),
                     'Mean (SD) or positives (%)': f"{int(values.sum())} ({100 * values.mean():.1f}%)",
                     'Random-classifier PR-AUC, Table 1': f'{values.mean():.3f}', 'Random-classifier PR-AUC, Table 2': '0.5'})
    return pd.DataFrame(rows)


def table_c(s):
    rows = []
    for cohort in ['10_IL', '1000_IL', '1000_US', '32_NE']:
        n = s[cohort]['cross_cohort']
        n_test = math.ceil(0.15 * n)   # sklearn train_test_split(test_size=0.15) rounds the test size up
        rows.append({'Cohort': cohort, 'Participants with age, sex and BMI': n, 'As source: training (85%)': n - n_test,
                     'As source: within-cohort test and early stopping (15%)': n_test, 'As target: tested on': n})
    return pd.DataFrame(rows)


def main():
    for path in (OUTPUT.with_suffix('.xlsx'),):
        if path.exists():
            raise FileExistsError(f'{path} already exists, not overwriting')
    stats = cohort_statistics()
    sheets = {'A': table_a(stats), 'B': table_b(), 'C': table_c(stats)}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUTPUT.with_suffix('.xlsx')) as writer:
        for name, sheet in sheets.items():
            sheet.to_excel(writer, sheet_name=name, index=False)
            sheet.to_csv(OUTPUT.parent / f'{OUTPUT.name}_{name}.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 60)
    for name, sheet in sheets.items():
        print(name); print(sheet.to_string(index=False), '\n')


if __name__ == '__main__':
    main()
