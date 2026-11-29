"""
scGPT trained from scratch on the species abundances; the sample embedding is the L2-normalised <cls> token.
Runs in scGPT's own environment (scGPT 0.2.1, Python 3.10.6, torch 2.1.2).
Output: <output_dir>/new_emb.csv (samples x 256) and <output_dir>/best_model.pt.

Usage:
    python scgpt_train_and_embed.py <pretraining table .csv> <output_dir>
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchtext._torchtext import Vocab as VocabPybind
from torchtext.vocab import Vocab

from scgpt.loss import masked_mse_loss
from scgpt.model import TransformerModel
from scgpt.preprocess import Preprocessor
from scgpt.tokenizer import random_mask_value, tokenize_and_pad_batch
from scgpt.utils import set_seed

SEED = 42
DETECTION_LIMIT = 1e-4
N_BINS = 25
MASK_RATIO = 0.4
MASK_VALUE = -1
PAD_VALUE = -2
PAD_TOKEN = '<pad>'
SPECIAL_TOKENS = [PAD_TOKEN, '<cls>', '<eoc>']
N_TOP_VARIABLE = 1000          # 1000 > 902 species: all are kept
MAX_SEQ_LEN = N_TOP_VARIABLE + 1
EMBEDDING_DIM = 256            # also the feed-forward (hidden) dimension
N_LAYERS = 3
N_HEADS = 32
DROPOUT = 0.2
LEARNING_RATE = 1e-3
LR_DECAY_PER_EPOCH = 0.9
BATCH_SIZE = 64
EPOCHS = 25
DAB_WEIGHT = 1.0               # adversarial batch discriminator
AMP = True                     # automatic mixed precision

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_data(table_path):
    """AnnData of the abundances (undetected = 0), in scGPT's layout."""
    table = pd.read_csv(table_path).set_index('SampleName')
    table = table[table.std().sort_values(ascending=False).index.values[:N_TOP_VARIABLE]]
    table[table == DETECTION_LIMIT] = 0
    # single batch: every sample gets the same label
    obs = pd.DataFrame({'celltype': 0, 'str_batch': 0, 'SampleName': table.index.values})
    adata = AnnData(X=table.values, obs=obs)
    adata.obs['batch_id'] = adata.obs['str_batch'].astype(str).astype('category').cat.codes.values
    adata.var = pd.DataFrame({'gene_name': table.columns.values})
    return adata, list(table.index.values)


def preprocess(adata):
    """scGPT's preprocessor: no filtering, no total normalisation, no variable-gene subsetting; log1p, then binning."""
    Preprocessor(use_key='X', filter_gene_by_counts=False, filter_cell_by_counts=False, normalize_total=False,
                 result_normed_key='X_normed', log1p=True, result_log1p_key='X_log1p', subset_hvg=False,
                 hvg_flavor='cell_ranger', binning=N_BINS, result_binned_key='X_binned')(adata, batch_key='str_batch')
    return adata.layers['X_binned']


def tokenize(values, gene_ids, vocab):
    return tokenize_and_pad_batch(values, gene_ids, max_len=MAX_SEQ_LEN, vocab=vocab, pad_token=PAD_TOKEN,
                                  pad_value=PAD_VALUE, append_cls=True, include_zero_gene=True)


class SeqDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return self.data['gene_ids'].shape[0]

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.data.items()}


def masked_loader(tokenized, batch_labels):
    """New random masks; batches in a fixed order."""
    masked = random_mask_value(tokenized['values'], mask_ratio=MASK_RATIO, mask_value=MASK_VALUE, pad_value=PAD_VALUE)
    data = {'gene_ids': tokenized['genes'], 'values': masked, 'target_values': tokenized['values'],
            'batch_labels': torch.from_numpy(batch_labels).long()}
    return DataLoader(SeqDataset(data), batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0,
                      pin_memory=True)


def run_batch(model, batch, vocab, gepc):
    gene_ids, values = batch['gene_ids'].to(device), batch['values'].to(device)
    targets, batch_labels = batch['target_values'].to(device), batch['batch_labels'].to(device)
    output = model(gene_ids, values, src_key_padding_mask=gene_ids.eq(vocab[PAD_TOKEN]), batch_labels=batch_labels,
                   **({'MVC': True, 'ECS': False} if gepc else {}))
    masked_positions = values.eq(MASK_VALUE)
    return output, targets, batch_labels, masked_positions


def train_epoch(model, loader, vocab, optimizer, scaler):
    model.train()
    for batch in loader:
        with torch.cuda.amp.autocast(enabled=AMP):
            output, targets, batch_labels, masked = run_batch(model, batch, vocab, gepc=True)
            # masked MSE from the output tokens + masked MSE from GEPC + batch-discriminator loss (zero with one batch)
            loss = (masked_mse_loss(output['mlm_output'], targets, masked)
                    + masked_mse_loss(output['mvc_output'], targets, masked)
                    + DAB_WEIGHT * nn.functional.cross_entropy(output['dab_output'], batch_labels))
        model.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
        scaler.step(optimizer)
        scaler.update()


def validation_mse(model, loader, vocab):
    """Masked MSE of the output tokens, averaged over samples."""
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            with torch.cuda.amp.autocast(enabled=AMP):
                output, targets, _, masked = run_batch(model, batch, vocab, gepc=False)
                total += masked_mse_loss(output['mlm_output'], targets, masked).item() * len(targets)
            n += len(targets)
    return total / n


def embed(model, binned, gene_ids, vocab, batch_ids):
    """<cls> token of every sample, L2-normalised."""
    model.eval()
    tokenized = tokenize(binned, gene_ids, vocab)
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=AMP):
        embeddings = model.encode_batch(tokenized['genes'], tokenized['values'].float(),
                                        src_key_padding_mask=tokenized['genes'].eq(vocab[PAD_TOKEN]),
                                        batch_size=BATCH_SIZE, batch_labels=torch.from_numpy(batch_ids).long(),
                                        time_step=0, return_np=True)
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


def main(table_path, output_dir):
    output_dir = Path(output_dir)
    output_path = output_dir / 'new_emb.csv'
    if output_path.exists():
        raise FileExistsError(f'{output_path} already exists, not overwriting')
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    adata, sample_names = load_data(table_path)
    binned = preprocess(adata)
    batch_ids = np.array(adata.obs['batch_id'].tolist())
    genes = adata.var['gene_name'].tolist()

    train_values, valid_values, train_batches, valid_batches = train_test_split(binned, batch_ids, test_size=0.1,
                                                                                shuffle=True)
    vocab = Vocab(VocabPybind(genes + SPECIAL_TOKENS, None))
    vocab.set_default_index(vocab[PAD_TOKEN])
    gene_ids = np.array(vocab(genes), dtype=int)
    tokenized_train, tokenized_valid = tokenize(train_values, gene_ids, vocab), tokenize(valid_values, gene_ids, vocab)

    model = TransformerModel(len(vocab), EMBEDDING_DIM, N_HEADS, EMBEDDING_DIM, N_LAYERS, vocab=vocab, dropout=DROPOUT,
                             pad_token=PAD_TOKEN, pad_value=PAD_VALUE, do_mvc=True, do_dab=True, use_batch_labels=True,
                             num_batch_labels=len(set(batch_ids)), domain_spec_batchnorm=True, n_input_bins=N_BINS,
                             ecs_threshold=0.0, explicit_zero_prob=False, use_fast_transformer=True,
                             pre_norm=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, eps=1e-4 if AMP else 1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=LR_DECAY_PER_EPOCH)
    scaler = torch.cuda.amp.GradScaler(enabled=AMP)

    best_loss, best_model = float('inf'), None
    for epoch in range(1, EPOCHS + 1):
        train_loader = masked_loader(tokenized_train, train_batches)
        valid_loader = masked_loader(tokenized_valid, valid_batches)
        train_epoch(model, train_loader, vocab, optimizer, scaler)
        loss = validation_mse(model, valid_loader, vocab)
        print(f'epoch {epoch}: validation masked MSE {loss:.4f}')
        if loss < best_loss:
            best_loss, best_model, best_epoch = loss, copy.deepcopy(model), epoch
        scheduler.step()

    torch.save(best_model.state_dict(), output_dir / 'best_model.pt')
    embeddings = embed(best_model, binned, gene_ids, vocab, batch_ids)
    pd.DataFrame(embeddings, index=sample_names).to_csv(output_path)
    print(f'epoch {best_epoch} kept; embeddings of {len(embeddings)} samples saved to {output_path}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
