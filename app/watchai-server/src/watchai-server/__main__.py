import gradio as gr
import numpy as np
import pandas as pd
import torch
from pydantic import DirectoryPath, FilePath
from pydantic_settings import BaseSettings, SettingsConfigDict
from pytorch_metric_learning import distances
from pytorch_metric_learning.utils.inference import InferenceModel, MatchFinder

from watchai.models.backbone import SwinEmbedder

UNKNOWN_STR = "unknown"


class ServerConfig(BaseSettings):
    model_config = SettingsConfigDict(
        cli_parse_args=True,
        cli_use_class_docs_for_groups=True,
        env_prefix="WATCHAI_SERVER_",
    )

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    model_name: str = "convnextv2_tiny.fcmae_ft_in22k_in1k_384"
    emb_dim: int = 256

    ckpt_dir: DirectoryPath
    index_path: FilePath
    train_meta: FilePath


class WatchAIApp:
    def __init__(self, config: ServerConfig):
        self.config = config
        # load model
        trunk_path = config.ckpt_dir / "trunk_best17.pth"  # TODO
        embedder_path = config.ckpt_dir / "embedder_best17.pth"
        model = SwinEmbedder(config.model_name, config.emb_dim)
        model.load_ckpts(trunk_path, embedder_path)
        self.im = InferenceModel(
            model.backbone.to(config.device),
            model.embedding.to(config.device),
            match_finder=MatchFinder(
                distance=distances.CosineSimilarity(), threshold=0.9
            ),
            data_device=config.device,
        )
        self.im.load_knn_func(self.config.index_path.as_posix())
        self.transform = model.desired_transform()
        # load class info
        table: pd.DataFrame = pd.read_pickle(self.config.train_meta)
        self.mids = table["mids"].to_numpy()
        self.brand = table["brand"].to_numpy()
        self.model = table["model"].to_numpy()

    def match(self, img: np.ndarray):
        return self.topk(img, 1)[0]

    def topk(self, img: np.ndarray, topk: int = 10):
        it = self.transform(img).unsqueeze(0)
        dist, idx = self.im.get_nearest_neighbors(it, topk)
        dist = dist.cpu().squeeze(0).numpy()
        idx = idx.cpu().squeeze(0).numpy()
        return pd.DataFrame(
            dict(brand=self.brand[idx], model=self.model[idx], distances=dist)
        )

    __call__ = topk


if __name__ == "__main__":
    config = ServerConfig(_cli_parse_args=True)  # type: ignore
    app = WatchAIApp(config)
    demo = gr.Interface(
        fn=app.topk,
        inputs=[gr.Image(type="pil"), gr.Number(1, minimum=1, maximum=100, step=1)],
        outputs=gr.DataFrame(
            headers=["brand", "model"], col_count=2, show_row_numbers=True
        ),
        title="WatchAI",
        description="demo web app of WatchAI",
        api_name=None,
        flagging_mode="never",
    )
    demo.launch()
