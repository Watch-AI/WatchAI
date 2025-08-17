from functools import cached_property
from itertools import chain
from typing import Callable, Iterable

import numpy as np
from pytorch_metric_learning.datasets import BaseDataset


class augwrapper(BaseDataset):
    def __init__(
        self,
        dataset: BaseDataset,
        transform: Callable,
    ):
        self.dataset = dataset
        self.transform = transform

        self.generate_split = self.dataset.generate_split  # type: ignore
        self.download_and_remove = self.dataset.download_and_remove  # type: ignore

    def __len__(self):
        return super().__len__() << 1

    @cached_property
    def paths(self):
        paths: Iterable[str] | np.ndarray = getattr(self.dataset, "paths")
        if isinstance(paths, np.ndarray):
            return np.repeat(paths, 2, 0)
        return list(chain(*([p] * 2 for p in paths)))

    @cached_property
    def labels(self):
        labels: Iterable[int | tuple[int, ...]] | np.ndarray = getattr(
            self.dataset, "labels"
        )
        if isinstance(labels, np.ndarray):
            return np.repeat(labels, 2, 0)
        return list(chain(*([i] * 2 for i in labels)))

    def __getitem__(self, idx):
        if idx & 1:
            img, label = super().__getitem__(idx >> 1)
            return self.transform(img), label
        else:
            return super().__getitem__(idx >> 1)
