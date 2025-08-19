from pathlib import Path

import torch
from pydantic import DirectoryPath
from pydantic_settings import BaseSettings, SettingsConfigDict
from pytorch_metric_learning import distances
from pytorch_metric_learning.utils.inference import InferenceModel, MatchFinder
from torch.utils.data import DataLoader

from watchai.dataset.watch import WatchSet, get_dataset_table
from watchai.models.backbone import SwinEmbedder


class TestConfig(BaseSettings):
    model_config = SettingsConfigDict(
        cli_parse_args=True,
        cli_use_class_docs_for_groups=True,
        env_prefix="WATCHAI_",
    )

    ckpt_dir: DirectoryPath
    val_test: bool = False
    device: str = "cuda:7" if torch.cuda.is_available() else "cpu"
    model_name: str = "convnextv2_tiny.fcmae_ft_in22k_in1k_384"
    emb_dim: int = 256
    data_root: DirectoryPath = Path("data/raw")
    batch_size: int = 512
    topk: int = 10

    @property
    def index_path(self):
        return self.ckpt_dir / (self.model_name + ".index")
    
    @property
    def table_cache(self):
        return self.data_root / "train_meta.pkl"


def main():
    trunk_path = config.ckpt_dir / "trunk_best17.pth"
    embedder_path = config.ckpt_dir / "embedder_best17.pth"
    model = SwinEmbedder(config.model_name, config.emb_dim)
    model.load_ckpts(trunk_path, embedder_path)

    im = InferenceModel(
        model.backbone.to(config.device),
        model.embedding.to(config.device),
        match_finder=MatchFinder(distance=distances.CosineSimilarity(), threshold=0.9),
        data_device=config.device,
    )
    transform = model.desired_transform()

    if config.index_path.exists():
        im.load_knn_func(config.index_path.as_posix())
    else:
        train_dataset = WatchSet(
            root=config.data_root,
            download=False,
            transform=transform,
            split="train",
        )
        im.train_knn(train_dataset)
        im.save_knn_func(config.index_path.as_posix())

    if config.table_cache.exists():
        import pandas as pd
        train_table = pd.read_pickle(config.table_cache)
    else:
        table = get_dataset_table(config.data_root)
        train_table = table.query("cate == '主图'")
        train_table.to_pickle(config.table_cache)

    mids = train_table["mids"].to_numpy()

    if config.val_test:
        val_dataset = WatchSet(
            root=config.data_root, download=False, transform=transform, split="test"
        )
        num_all = num_acc = 0
        for img, label in DataLoader(val_dataset, config.batch_size, num_workers=32):
            dist, idx = im.get_nearest_neighbors(img, config.topk)  # [B, k]
            pred_mids = mids[idx.cpu().numpy()]
            correct = (label[:, :1] == pred_mids).any(-1)
            num_all += correct.size(0)
            num_acc += correct.sum()

        print(f"{num_acc} in {num_all}, {num_acc / num_all:.4f}@k={config.topk}")


if __name__ == "__main__":
    config = TestConfig(_cli_parse_args=True)  # type: ignore
    main()
    