"""CPU training for small networks with reproducible minibatches."""
from dataclasses import dataclass
import torch
from torch import nn

from src.dataset import loader
from src.networks import GRU, MLP


@dataclass(frozen=True)
class Config:
    hidden: int = 16
    layers: int = 1
    tabular: int = 16
    combined: int = 16
    dropout: float = .2
    batch_size: int = 64
    lr: float = .001
    weight_decay: float = .001
    epochs: int = 50
    patience: int = 7
    clip: float = 1.


DEFAULT = Config()
SEEDS = (42, 123, 456)
MODELS = ("MLP", "GRU", "shuffled")


def initialize(data, name, seed, cfg):
    torch.manual_seed(seed)
    common = dict(inputs=data.x.shape[1], tabular=cfg.tabular,
                  combined=cfg.combined, dropout=cfg.dropout)
    if name == "MLP":
        return MLP(**common)
    if name in ("GRU", "shuffled"):
        return GRU(**common, channels=data.events.shape[2], hidden=cfg.hidden, layers=cfg.layers)
    raise ValueError(name)


def train_epoch(model, batches, optimizer, clip):
    model.train()
    total = 0.
    loss_fn = nn.BCEWithLogitsLoss()
    for x, events, lengths, y in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x, events, lengths), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(batches.dataset)


@torch.no_grad()
def logits(model, data):
    model.eval()
    return torch.cat([model(x, seq, lengths) for x, seq, lengths, _ in loader(data, 512, 0)])


def fit(data, name, seed, *, validation=None, epochs=None, cfg=DEFAULT, factory=initialize):
    """Either select an epoch by inner loss, or refit with a fixed budget."""
    if (validation is None) == (epochs is None):
        raise ValueError("Provide either inner validation or a fixed epoch count")
    model = factory(data, name, seed, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    batches = loader(data, cfg.batch_size, seed, training=True)
    best, best_loss, history = 0, float("inf"), []
    for epoch in range(1, (cfg.epochs if epochs is None else epochs) + 1):
        train_loss = train_epoch(model, batches, optimizer, cfg.clip)
        if validation is not None:
            value = nn.functional.binary_cross_entropy_with_logits(logits(model, validation),
                                                                   validation.y).item()
            history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=value))
            if value < best_loss:
                best, best_loss = epoch, value
            if epoch - best >= cfg.patience:
                break
    return (best, history) if validation is not None else model


def experiment(inner, outer, name, seed, cfg=DEFAULT):
    if name == "shuffled":
        inner = tuple(group.shuffled(seed + i) for i, group in enumerate(inner))
        outer = tuple(group.shuffled(seed + 2 + i) for i, group in enumerate(outer))
    best, history = fit(inner[0], name, seed, validation=inner[1], cfg=cfg)
    model = fit(outer[0], name, seed, epochs=best, cfg=cfg)
    predictions = logits(model, outer[1]).sigmoid().numpy()
    return predictions, best, history
