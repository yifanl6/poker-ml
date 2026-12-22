"""Fit both scalers on a fitting subset and right-pad after scaling."""
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

from src.logistic import preprocessor
from src.sequences import CONT, FEATURES


class Decisions(Dataset):
    def __init__(self, tabular, sequences, labels):
        self.x = torch.as_tensor(tabular, dtype=torch.float32)
        self.lengths = torch.tensor([len(row) for row in sequences])
        self.events = pad_sequence([torch.as_tensor(row, dtype=torch.float32) for row in sequences],
                                   batch_first=True)
        self.y = torch.as_tensor(labels, dtype=torch.float32)
        if not (len(self.x) == len(self.lengths) == len(self.y)) or self.lengths.min() < 1:
            raise ValueError("Inconsistent batch or empty sequence")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.events[idx], self.lengths[idx], self.y[idx]

    def shuffled(self, seed):
        """One fixed permutation per row per seed. Keep padding out of every draw."""
        rng = np.random.default_rng(seed)
        rows = [row[rng.permutation(n)] for row, n in zip(self.events, self.lengths.tolist())]
        return Decisions(self.x, rows, self.y)


def loader(dataset, batch_size, seed, training=False):
    # Give the dataset an entire index list for one vectorized lookup per batch.
    sampler = (RandomSampler(dataset, generator=torch.Generator().manual_seed(seed))
               if training else SequentialSampler(dataset))
    return DataLoader(dataset, batch_size=None, sampler=BatchSampler(sampler, batch_size, False))


def prepare(frame, sequences, target, train, hold):
    """Indices are positional. No held-out values or zero padding enter either fit."""
    if set(frame.iloc[train].family) & set(frame.iloc[hold].family):
        raise ValueError("Recording family overlap")
    cols = FEATURES[target]
    tab = preprocessor(cols).fit(frame.iloc[train][cols])
    scaler = StandardScaler().fit(np.concatenate([sequences[i][:, -len(CONT):] for i in train]))

    def transform(indices):
        part = frame.iloc[indices]
        x = tab.transform(part[cols])
        if hasattr(x, "toarray"):
            x = x.toarray()
        events = np.concatenate([sequences[i] for i in indices])
        events[:, -len(CONT):] = scaler.transform(events[:, -len(CONT):])
        seq = np.split(events, part.length.cumsum().values[:-1])
        return Decisions(x, seq, part[target].to_numpy(copy=True))

    return transform(train), transform(hold)
