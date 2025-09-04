import timm
import torch
import torch.nn as nn
from timm.data.config import resolve_data_config
from timm.data.transforms_factory import create_transform
from torchvision.transforms.transforms import Compose as ComposeV1
from torchvision.transforms.v2 import RGB, Compose


class SwinEmbedder(nn.Module):
    def __init__(
        self,
        model_name: str,
        emb_dim: int = 512,
        num_classes: int | None = None,
        checkpoint_path: str | None = None,
    ):
        super().__init__()

        if checkpoint_path:
            pretrained_cfg_overlay = dict(file=checkpoint_path)
        else:
            pretrained_cfg_overlay = None

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained_cfg_overlay is not None,
            num_classes=0,
            pretrained_cfg_overlay=pretrained_cfg_overlay,
        )

        if callable(f := getattr(self.backbone, "reset_classifier", None)):
            f(0)  # remove classifier

        # 本地加载权重
        # if checkpoint_path:
        #     print(f"🟡  Loading local Swin weights: {checkpoint_path}")
        #     sd = torch.load(checkpoint_path, map_location="cpu")

        #     if "model" in sd:
        #         sd = sd["model"]
        #     missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
        #     print(
        #         "   missing keys:", missing[:4], "…  unexpected:", unexpected[:4], "…"
        #     )

        if f := getattr(self.backbone, "num_features", None):
            self.embedding = nn.Linear(f, emb_dim)
            print(f"Init embedder: {self.embedding}")
        else:
            self.embedding = nn.Identity()

        if num_classes:
            self.classifier = nn.Linear(emb_dim, num_classes)
        else:
            self.classifier = nn.Identity()

    def forward(self, x):
        x = self.backbone(x)  # (B, C)
        # print("Input shape to SwinEmbedder:", x.shape)   # 应该为 [B, C, H, W]
        x = self.embedding(x)  # (B, emb_dim)
        # print("Backbone output shape:", x.shape)   # 应该是 [B, num_features]
        return x

    def desired_transform(self) -> Compose:
        T = create_transform(**resolve_data_config(self.backbone.pretrained_cfg))
        assert isinstance(T, ComposeV1)
        # since some images are L mode, we'd better add a ToRGB transform
        return Compose([*T.transforms[:-1], RGB(), T.transforms[-1]])

    def load_ckpts(self, trunk_path, embedder_path, classifier_path=None):
        self.backbone.load_state_dict(
            torch.load(trunk_path, weights_only=True), strict=False
        )
        self.embedding.load_state_dict(torch.load(embedder_path, weights_only=True))
        if classifier_path:
            self.classifier.load_state_dict(
                torch.load(classifier_path, weights_only=True)
            )
