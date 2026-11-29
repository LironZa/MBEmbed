# MBEmbed
Model for metagenomic gut microbiome representations

**"MBEmbed: self-supervised gut microbiome representations improve downstream prediction in data-limited and cross-cohort settings"**

*An earlier version of this work was presented at the ICML 2025 Workshop on Generative AI in Biology and the Workshop on Multi-modal Foundation Models and Large Language Models for Life Sciences: [https://openreview.net/forum?id=2JsJqQbjJn](https://openreview.net/forum?id=2JsJqQbjJn)*

---

## Abstract

Machine learning from gut microbiome data is limited by small sample sizes in most studies and poor generalization across cohorts due to batch effects, restricting the development of robust predictive models. Here we present MBEmbed, a pretrained representation learning model for gut microbiome data, trained on 85,364 metagenomic samples. We trained multiple self-supervised learning architectures, including masked autoencoders and two architectures adapted from single-cell RNA sequencing (scVI and scGPT), to generate embeddings from bacterial abundance profiles. Through systematic benchmarking, we show that while gains over raw bacterial abundances are modest or absent when thousands of labeled samples are available, the learned representations provide an advantage in two scenarios: first, when training predictive models with very limited labeled data (100 samples), where the released masked autoencoder (MAE-30%) improved prediction of age (r = 0.11 vs. 0.06), BMI (r = 0.15 vs. 0.11), visceral fat mass (r = 0.23 vs. 0.18) and drug usage (PR-AUC = 0.79 vs. 0.73); and second, when generalizing across cohorts, where it outperformed raw abundances in 33 of 36 cohort-pair comparisons (mean improvement 13%, up to 81%). These advantages held when the evaluation cohort was excluded from pretraining, and none of four alternative representations, including a standard autoencoder and a published pretrained microbiome model, significantly outperformed it. We provide our best-performing pretrained model as a community resource, enabling microbiome researchers to improve prediction performance in small studies and generalization across cohorts.

---

## Content
This repository includes:
* `embed_new_samples.py` - prepares your samples, loads the pretrained masked autoencoder (30% masking) and generates sample representations (1,024 dimensions per sample)
* `model/mae30_encoder_weights.pt` - the weights of the pretrained encoder
* `model/model_species_reference.csv` - the model's 902 species, in input order: their genome IDs in the WIS reference set and their species names
* `example/` - a made-up input table of 10 samples (`example_input.csv`, genome IDs as columns) and its embeddings (`example_output.csv`)
* `manuscript_analyses/` - the code behind the paper's analyses and model training (see its README). It shows how the results were produced; it depends on our lab's internal data and tools, so it is not meant to run as is
* `requirements.txt`
* `LICENSE`

---

## Input
A table of species relative abundances: samples as rows, species as columns, sample IDs in the first column.

The model's 902 inputs are representative genomes of the WIS human gut reference set (Leviatan et al., Nat Commun
13:3863, 2022; genomes on Figshare, doi:10.6084/m9.figshare.16885261). `model/model_species_reference.csv` lists them by
their ID in that set (`rep_id`, e.g. `Rep_693`) and by species name. For input that matches the training data, profile
your samples against this reference as described in that paper (bowtie2 alignment; relative abundances from uniquely
mapped reads) and use `rep_id` as column names. Abundances from other references can be given by GTDB species name
(`species_name`); this matching is approximate (several genomes share a name, and naming differs between GTDB
releases) and was not tested.

Give each sample's full species profile, as proportions or percentages: the script rescales each sample to proportions,
treats abundances below 1e-4 as undetected, keeps the model's species and rescales them to sum to 1, as was done for
the training data. It reports how many of the model's species were found in your table.

---

## Quick Start
```bash
pip install -r requirements.txt
python embed_new_samples.py example/example_input.csv my_example_output.csv   # should match example/example_output.csv
python embed_new_samples.py your_data.csv my_embeddings.csv
```
The output has one row per sample (indexed by your sample IDs) and 1,024 columns, `embedding_0` to `embedding_1023`.

Or from Python:
```python
import pandas as pd
from embed_new_samples import get_sample_representations

# Load your microbiome data (samples as rows, species as columns)
data = pd.read_csv("your_data.csv", index_col=0)

# Generate embeddings (also saved to my_embeddings.csv)
embeddings = get_sample_representations(input_samples_df=data, output_path="my_embeddings.csv")
```

---

## Contact

For any questions, please open an [issue on this repository](https://github.com/LironZa/MBEmbed/issues) or contact Liron Zahavi at liron.zahavi at weizmann.ac.il.
