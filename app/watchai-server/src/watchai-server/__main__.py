import gradio as gr
import numpy as np
import pandas as pd
import torch
from pydantic import DirectoryPath, FilePath
from pydantic_settings import BaseSettings, SettingsConfigDict
from pytorch_metric_learning import distances
from pytorch_metric_learning.utils.inference import InferenceModel, MatchFinder
from ultralytics.models.fastsam import FastSAM
from ultralytics.engine.results import Results
import PIL.Image as image
from gradio.components.image_editor import EditorValue
from pathlib import Path

from watchai.models.backbone import SwinEmbedder

UNKNOWN_STR = "unknown"
OUTPUT_BLOCK = gr.Gallery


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
        self.sam = FastSAM("model/FastSAM-x.pt").to(config.device)
        trunk_path = config.ckpt_dir / "trunk_best4.pth"  # TODO
        embedder_path = config.ckpt_dir / "embedder_best4.pth"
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
        self.path = table["path"].to_numpy()

    def detect(self, ev: EditorValue):
        print(ev)
        im = ev["background"]
        assert isinstance(im, image.Image)

        point_results: list[Results] = self.sam(
            im, points=[im.width / 2, im.height / 2], conf=0.25, imgsz=640
        )
        result = point_results[0]
        if result.boxes is None:
            return im
        result.plot(show=False, save=True, filename=(Path("out/app") / Path(result.path).name).as_posix())
        bbox = (
            result.boxes.xyxy
            if isinstance(result.boxes.xyxy, np.ndarray)
            else result.boxes.xyxy.cpu().numpy()
        )
        x1_union = bbox[:, 0].min()
        y1_union = bbox[:, 1].min()
        x2_union = bbox[:, 2].max()
        y2_union = bbox[:, 3].max()
        return im.crop((x1_union, y1_union, x2_union, y2_union)).convert("RGB")

    def match(self, img: EditorValue):
        return self.topk(img, 1)[0]

    def topk(self, img: EditorValue, topk: int = 10):
        it = self.transform(self.detect(img)).unsqueeze(0)
        dist, idx = self.im.get_nearest_neighbors(it, topk)
        dist = dist.cpu().squeeze(0).numpy()
        idx = idx.cpu().squeeze(0).numpy()
        match OUTPUT_BLOCK:
            case gr.JSON:
                return [
                    dict(
                        brand=str(self.brand[i]),
                        model=str(self.model[i]),
                        dist=float(d),
                    )
                    for i, d in zip(idx, dist)
                ]
            case gr.Gallery:
                return [
                    (
                        image.open(str(self.path[i])),
                        f"{self.brand[i]}/{self.model[i]} ({d:.4f})",
                    )
                    for i, d in zip(idx, dist)
                ]
            case _:
                raise TypeError(OUTPUT_BLOCK)

    __call__ = topk


if __name__ == "__main__":
    config = ServerConfig(_cli_parse_args=True)  # type: ignore
    app = WatchAIApp(config)
    demo = gr.Interface(
        fn=app.topk,
        inputs=[gr.ImageEditor(type="pil", height=420), gr.Slider(1, 100, 10, step=1)],
        outputs=OUTPUT_BLOCK(),
        title="WatchAI",
        description="demo web app of WatchAI",
        api_name=None,
        flagging_mode="never",
    )
    demo.launch()
