from pathlib import Path

import torch
from pydantic import DirectoryPath, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# -------------------- 配置 --------------------
class PerspectiveConfig(BaseSettings):
    degrees: float = 180.0
    translate: tuple[float, float] = 0.05, 0.05
    scale: tuple[float, float] = 0.5, 1.0
    shear: float = 30.0


class SimCLRConfig(BaseSettings):
    size: int = 1
    s: float = 1


class DataloadConfig(BaseSettings):
    batch_size: int = 128
    num_workers: int = 32


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        cli_parse_args=True,
        cli_use_class_docs_for_groups=True,
        env_prefix="WATCHAI_",
    )

    model_name: str = "convnextv2_tiny.fcmae_ft_in22k_in1k_384"
    emb_dim: int = 256
    train_loader: DataloadConfig = Field(default_factory=DataloadConfig)
    test_loader: DataloadConfig = Field(default_factory=DataloadConfig)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 20
    log_interval: int = 10
    log_dir: Path = Path("runs")
    data_root: DirectoryPath = Path("data/raw")
    perspective: PerspectiveConfig = Field(default_factory=PerspectiveConfig)
    simclr: SimCLRConfig = Field(default_factory=SimCLRConfig)
    use_dp: bool = False
