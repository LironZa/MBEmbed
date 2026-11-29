"""
Baseline MGM, step 2 of 2: sample embeddings from the pretrained MGM, frozen (no fine-tuning).
Runs in MGM's own environment (python 3.10, microformer-mgm 0.5.8, torch 2.0.1 CPU,
transformers 4.33.3), so it imports nothing from LabData. Input: mgm_input.py's genus table.

As in MGM's code and paper:
  - tokenizer: the package's MicroTokenizer.pkl, loaded with its CustomUnpickler (as in MGM's guideline notebook)
  - corpus: mgm.src.MicroCorpus, unchanged (keeps genera in its vocabulary, renormalises, z-scores with the MGnify
    mean / SD, ranks genera, adds <bos>/<eos>, pads / truncates to 512 tokens); samples with no known genus are
    dropped by MicroCorpus and are reported
  - model: the pretrained general model (GPT-2, 8 layers, 256 dimensions)
  - sample embedding: "element-wise mean pooling ... from our pre-trained model" (MGM paper, Methods) - the mean of
    the last layer's hidden states over the sample's tokens (attention mask = 1, i.e. including <bos> and <eos>).
    (The guideline notebook's last-token embedding is for fine-tuned models.)
Output: <output_dir>/MGM_meanpool.csv (samples x 256).

Usage (paths as arguments, since LabData is not importable here):
    python mgm_embed.py <MGM_input_genus.csv> <output_dir>      (with the MGM environment's python)
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from transformers import GPT2Model

from mgm.CLI.CLI_utils import find_pkg_resource
from mgm.src.MicroCorpus import MicroCorpus
from mgm.src.utils import CustomUnpickler, seed_everything

BATCH_SIZE = 256


def main(input_path, output_dir):
    output_path = os.path.join(output_dir, 'MGM_meanpool.csv')
    if os.path.exists(output_path):
        raise FileExistsError(f'{output_path} already exists, not overwriting')
    seed_everything(0)
    torch.set_num_threads(16)
    with open(find_pkg_resource('resources/MicroTokenizer.pkl'), 'rb') as f:
        tokenizer = CustomUnpickler(f).load()
    abundance = pd.read_csv(input_path, index_col=0)
    corpus = MicroCorpus(tokenizer=tokenizer, abu=abundance, max_len=512, preprocess=True)
    samples = corpus.data.index
    print(f'{len(abundance) - len(samples)} samples dropped by MicroCorpus (no genus in the vocabulary)')

    model = GPT2Model.from_pretrained(find_pkg_resource('resources/general_model')).eval()
    embeddings = []
    with torch.no_grad():
        for start in range(0, len(corpus), BATCH_SIZE):
            batch = corpus[start:start + BATCH_SIZE]
            length = int(batch['attention_mask'].sum(1).max())          # trim the shared padding (right-padded)
            ids, mask = batch['input_ids'][:, :length], batch['attention_mask'][:, :length]
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
            embeddings.append(((hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)).numpy())
            if start % (BATCH_SIZE * 40) == 0:
                print(f'{start + len(ids)} / {len(corpus)}', flush=True)
    representation = pd.DataFrame(np.concatenate(embeddings), index=samples,
                                  columns=[f'MGM{i + 1}' for i in range(model.config.n_embd)])
    representation.index.name = abundance.index.name
    representation.to_csv(output_path)
    print(f'saved {output_path} {representation.shape}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
