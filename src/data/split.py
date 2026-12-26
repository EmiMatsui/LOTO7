"""Chronological train / validation / test split."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Split:
    tune_start: int   # training draws before this fit tuning trials
    train_end: int    # [tune_start, train_end) scores tuning trials
    val_end: int      # [train_end, val_end) is validation
    total: int        # [val_end, total) is the final test

    @property
    def validation(self):
        return range(self.train_end, self.val_end)

    @property
    def test(self):
        return range(self.val_end, self.total)


def chronological_split(n, train=0.70, validation=0.15):
    train_end = round(n * train)
    val_end = round(n * (train + validation))
    return Split(train_end - (val_end - train_end), train_end, val_end, n)
