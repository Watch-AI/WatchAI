from itertools import islice

import numpy as np

from watchai.dataset.watch import WatchSet

trainset = WatchSet("data/raw", "train")
valset = WatchSet("data/raw", "test")

G = np.array(trainset.paths)
for i, p in islice(zip(valset.labels[:, 0], valset.paths), 20):
    print(G[trainset.labels[:, 0] == i].item(), p)
