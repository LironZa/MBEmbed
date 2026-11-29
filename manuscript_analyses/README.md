# Manuscript analyses

The code that produced the paper's results. These scripts show how each result was made. They cannot be run outside
our lab: they read our data through the lab's internal data loaders (`LabData`) and submit jobs to our compute cluster
(`LabQueue`).

## Cohorts

| In the paper | In the code |
|---|---|
| 10_IL (Human Phenotype Project) | `10K`, also `HPP` |
| 1000_IL, 1000_US (DayTwo) | `D2` (split by country) |
| 32_NE (Dutch Microbiome Project) | `Lifeline_deep` |

## Folders

| Folder | Scripts |
|---|---|
| `data_and_tables/` | `data_handling.py`: the species tables (902 species, one sample per participant) and the phenotypes. `exclude_invalid_d2_ages.py`: 1000_IL ages with an invalid questionnaire date set to missing. `pretraining_split.py`: the masked autoencoders' 90/10 training / validation split. `supplementary_tables.py`: the datasets and metadata table |
| `pretraining/` | `autoencoder.py`: the masked autoencoders (10%, 30% and 70% masking). `transformer.py`: the masked transformer. `use_scVI.py`: scVI. `scgpt_train_and_embed.py`: scGPT (runs in scGPT's own environment) |
| `downstream/` | `extract_representations.py`: the sample embeddings. `predict_phen_regression_kfold.py`: Tables 1-2. `cross_cohort_prediction.py`: cross-cohort prediction |
| `baselines/` | PCA, CLR, vanilla autoencoder and MGM representations, and their comparison with the 30% masked autoencoder |
| `leave_10_IL_out/` | the 30% masked autoencoder pretrained without 10_IL, and the paper's analyses repeated with it |
| top level | `manuscript_outputs.py`: output folders and figure saving. `utils.py`: shared helpers |

The imports and the `Usage` lines in the scripts use module paths from the lab's repository, which is organised
differently. This table maps those modules to files in this folder:

| Module in the lab repository (`LabData.DataAnalyses.MicrobiomeModelling.`...) | File here |
|---|---|
| `data_handling`, `exclude_invalid_d2_ages` | `data_and_tables/` |
| `utils` | `utils.py` |
| `RepresentationAndPrediction.manuscript_outputs` | `manuscript_outputs.py` |
| `RepresentationAndPrediction.CreateRepresentation.{autoencoder, transformer, use_scVI}` | `pretraining/` |
| `RepresentationAndPrediction.CreateRepresentation.pretraining_split` | `data_and_tables/` |
| `RepresentationAndPrediction.DonwstreamTasks.*` | `downstream/` |
| `RepresentationAndPrediction.Baselines.*` | `baselines/` |
| `RepresentationAndPrediction.LeaveHPPOut.*` | `leave_10_IL_out/` |
| `RepresentationAndPrediction.SupplementaryTables.supplementary_tables` | `data_and_tables/` |

## Manuscript items

| Item | Script |
|---|---|
| Table 1, S1 Table (all 10_IL participants, 4 x 5-fold cross-validation) | `downstream/predict_phen_regression_kfold.py` (`Config('full')`) |
| Table 2, S2 Table (100 training / 100 test participants, 100 repetitions) | `downstream/predict_phen_regression_kfold.py` (`Config('n100')`) |
| Fig 2 (cross-cohort prediction relative to raw abundances), S4 Fig (cross-cohort heatmaps) | `downstream/cross_cohort_prediction.py` |
| S1-S3 Figs (training of the masked autoencoders) | `pretraining/autoencoder.py` (saved during training) |
| S3-S4 Tables, S5-S6 Figs (comparison with the baseline representations) | `baselines/run_and_compare.py` |
| S7 Fig (training of the standard autoencoder) | `baselines/vanilla_ae.py` (saved during training) |
| S5-S6 Tables, S8 Fig (pretraining without 10_IL) | `leave_10_IL_out/run_and_analyze.py`, `leave_10_IL_out/figure_and_supp_tables.py` |
| S9 Fig (training of the 30% masked autoencoder without 10_IL) | `leave_10_IL_out/train_and_embed.py` (saved during training) |
| S7-S8 Tables (datasets; 10_IL phenotypes) | `data_and_tables/supplementary_tables.py` |

Fig 1 is a schematic. S9 Table (hyperparameters) lists the settings in these scripts.

## Order of the steps

1. Data: `data_handling.py`, `exclude_invalid_d2_ages.py`, `pretraining_split.py`.
2. Pretraining: `autoencoder.py`, `transformer.py`, `use_scVI.py` and `scgpt_train_and_embed.py`.
3. Embeddings: `extract_representations.py`.
4. Tables 1-2 and cross-cohort prediction: `predict_phen_regression_kfold.py` and `cross_cohort_prediction.py`.
5. Pretraining without 10_IL: `train_and_embed.py` (`train`, then `embed`), `run_and_analyze.py` (`run`, for `tables`
   and for `cross`; `run` also analyzes, and `analyze` repeats only the analysis), then `figure_and_supp_tables.py`.
   `distribution_check.py` (is 10_IL in-distribution for the encoder trained without it?) can run at any point after
   `train_and_embed.py`.
6. Baselines:
   - representations: `pca_clr.py` (`pca`, `clr`), `vanilla_ae.py` (`train`, then `embed`), `mgm_input.py`, then
     `mgm_embed.py`, which runs in MGM's own environment;
   - analyses: `run_and_compare.py` (`run`, then `compare`, for `table1`, `table2` and `cross`).
7. Datasets table: `supplementary_tables.py`.

Steps 5 and 6 reuse the raw-abundance and 30% masked-autoencoder results from step 4. In the Tables 1-2 settings they
check that every split tested the same participants; the cross-cohort settings use the same metadata file and seed.
