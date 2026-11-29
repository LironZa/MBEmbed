"""
Pretraining metadata with invalid 1000_IL ages set to missing (input of the cross-cohort analyses and of the datasets table).

DayTwo does not record a date of birth: SubjectLoader derives the year of birth as questionnaire year - the age
reported in the questionnaire, and the metadata age is then sample year - year of birth. In the raw DayTwo Israel
questionnaire file (helpers_d2.d2_metadata_IL_file) 2,952 of this study's 1000_IL participants have a questionnaire
timestamp in January 1970 (a placeholder date), so their stored age is 47-52 years too high (stored ages 63-118). Their
age at sampling cannot be recovered (the questionnaire date is unknown), so 'age' and 'yob' are emptied for these rows.
The cross-cohort analyses use complete cases in age, sex and BMI, so these participants leave them; pretraining does
not use age. Every other cell is copied as text, unchanged.

Input:  DATA/10K_D2_Lifeline_deep_bf500_ex_feats_full_mb_metadata.csv (unchanged); the raw DayTwo Israel questionnaire file
Output: DATA/10K_D2_Lifeline_deep_bf500_ex_feats_full_mb_metadata_D2invalidAgeMissing.csv

Usage, from the repository root:
    python -m LabData.DataAnalyses.MicrobiomeModelling.exclude_invalid_d2_ages
"""
from pathlib import Path

import pandas as pd

from LabData.DataLoaders import helpers_d2
from LabData.DataAnalyses.MicrobiomeModelling.RepresentationAndPrediction.CreateRepresentation.pretraining_split import (
    PRETRAINING_METADATA)

OUTPUT = PRETRAINING_METADATA.with_name(PRETRAINING_METADATA.stem + '_D2invalidAgeMissing.csv')
N_INVALID = 2952


def participants_with_1970_questionnaire():
    """RegistrationCodes of DayTwo Israel participants whose questionnaire is dated 1970 in the raw file."""
    raw = pd.read_csv(helpers_d2.d2_metadata_IL_file, usecols=['client_id', 'timestamp'], low_memory=False)
    raw['RegistrationCode'] = helpers_d2.d2_participant_id_to_registration_code_for_col(raw, 'client_id')
    assert raw['RegistrationCode'].is_unique
    return set(raw.loc[pd.to_datetime(raw['timestamp']).dt.year == 1970, 'RegistrationCode'])


def main(output: Path = OUTPUT):
    if output.exists():
        raise FileExistsError(f'{output} already exists, not overwriting')
    metadata = pd.read_csv(PRETRAINING_METADATA, dtype=str, keep_default_na=False)   # text in, text out
    il_1000 = (metadata['StudyTypeID'].astype(float) == 1000) & (metadata['country'] == 'IL')
    rows = il_1000 & metadata['RegistrationCode'].isin(participants_with_1970_questionnaire())
    assert rows.sum() == N_INVALID, rows.sum()
    stored = metadata.loc[rows, 'age'].astype(float)
    metadata.loc[rows, ['age', 'yob']] = ''
    metadata.to_csv(output, index=False)
    print(f'{rows.sum()} 1000_IL samples (stored ages {stored.min():.0f}-{stored.max():.0f}): age and yob set to missing\n'
          f'saved {output}')


if __name__ == '__main__':
    main()
