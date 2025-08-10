from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL.Image as image
import seaborn as sns

from watchai.dataset import WatchSet

dataset = WatchSet("data/raw", "train+test")
dataset.generate_split()

with ThreadPoolExecutor() as p:
    it = p.map(lambda p: image.open(p).size, dataset.paths)
    d = np.array(list(it))

print("Collected", d.shape[0], "samples")
df = pd.DataFrame(dict(w=d[:, 0], h=d[:, 1]))
sns.scatterplot(df, x="w", y="h")

Path("out").mkdir(exist_ok=True, parents=True)
plt.savefig("out/r.jpg", dpi=300)
