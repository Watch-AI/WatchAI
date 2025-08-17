import logging
from collections import defaultdict
from functools import lru_cache
from os import PathLike, scandir
from pathlib import Path

import numpy as np
import pandas as pd
from pytorch_metric_learning.datasets import BaseDataset

log = logging.getLogger(__name__)


CATE = pd.CategoricalDtype(["主图", "官方图"])


class WatchSet(BaseDataset):
    """
    A dataset class for the Watch dataset, inheriting from BaseDataset.
    This class is used to handle the Watch dataset for metric learning tasks.
    """

    paths: list[str]
    labels: np.ndarray  # hierarchical, coarse to fine

    def download_and_remove(self):
        Path(self.root).symlink_to("/mnt/watchAI", True)

    def generate_split(self):
        log.info("Generating split: %s.", self.split)

        df = get_dataset_table(self.root)
        mids = df["mids"]
        bids = df["bids"]
        self.num_classes = (mids.max() + 1, bids.max() + 1)

        def _set_path_labels(cond):
            _df: pd.DataFrame = df[cond].reset_index(drop=True)
            self.paths = _df["path"].tolist()
            # fine-grained to coarse
            self.labels = np.array(list(zip(mids[cond].tolist(), bids[cond].tolist())))

        match self.split:
            case "train":
                _set_path_labels(df["cate"] == CATE.categories[0])
            case "test":
                _set_path_labels(
                    np.logical_and(df["cate"] == CATE.categories[1], df["mcnt"] == 1)
                )
                seen = set(self.labels[:, 0]).intersection(
                    mids[df["cate"] == CATE.categories[0]]
                )
                valid = np.isin(self.labels[:, 0], list(seen))
                self.labels = self.labels[valid]
                self.paths = [p for p, c in zip(self.paths, valid) if c]
            case "train+test":
                _set_path_labels(slice(None))
            case _:
                raise ValueError(f"Unknown split: {self.split}")

        log.info(
            "Loaded %d images with %d ways.",
            len(self.paths),
            len(set(self.labels[:, 0].tolist())),
        )


@lru_cache(maxsize=1)
def get_dataset_table(root: str | PathLike) -> "pd.DataFrame":
    """
    Returns a DataFrame containing the paths and labels of the Watch dataset.

    :param root: The root directory of the Watch dataset.
    :return: A DataFrame with columns 'brand', 'model' and 'path'.
    """
    root = Path(root)
    collect = defaultdict(list)

    with scandir(root) as e1:
        for brand in e1:
            if not brand.is_dir():
                log.debug(f"Skipping {brand} as it is not a directory.")
                continue

            with scandir(brand.path) as e2:
                for model in e2:
                    if not model.is_dir():
                        log.debug(f"Skipping {model} as it is not a directory.")
                        continue

                    model = Path(model)
                    for cate in CATE.categories:
                        cate_dir = next(model.glob(f"{cate}*"), None)
                        if cate_dir is None:
                            log.debug(f"{model / cate} does not exist, skipping.")
                            break  # 没有主图直接跳过，不想跳过就建一个文件或空文件夹

                        if not cate_dir.is_dir():
                            log.debug(f"{cate_dir} does not exist, skipping.")
                            continue

                        for img in cate_dir.glob("*.jpg"):
                            collect["brand"].append(brand.name)
                            collect["model"].append(model.name)
                            collect["cate"].append(cate)
                            collect["path"].append(img.absolute().as_posix())

    df = pd.DataFrame(collect)
    df["bids"] = df.groupby(["brand"]).ngroup()
    df["mids"] = df.groupby(["brand", "model"]).ngroup()
    df["mcnt"] = df.groupby(["brand", "model", "cate"])["path"].transform("size")
    return df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    dataset = WatchSet("data/raw", download=False, split="test")
    dataset.generate_split()
