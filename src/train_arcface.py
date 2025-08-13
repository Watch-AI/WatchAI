from pathlib import Path

import albumentations as A
import numpy as np
import pytorch_metric_learning.utils.logging_presets as LP
import torch
import torch.nn as nn
from pytorch_metric_learning.distances import LpDistance
from pytorch_metric_learning.losses import ArcFaceLoss, TripletMarginLoss
from pytorch_metric_learning.samplers import HierarchicalSampler
from pytorch_metric_learning.testers import WithSameParentLabelTester
from pytorch_metric_learning.trainers import MetricLossOnly
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator
from pytorch_metric_learning.utils.inference import CustomKNN
from torchvision.transforms import v2 as T

from watchai.dataset import WatchSet
from watchai.dataset.transforms import RandomPerspective
from watchai.models.backbone import SwinEmbedder
from watchai.settings import Config
from watchai.utils.train_utils import count_parameters, make_exp_name, print_train_info


def main():
    # -------------------- 模型 --------------------
    model = SwinEmbedder(
        emb_dim=config.emb_dim,
        model_name=config.model_name,
        checkpoint_path="model/swin_tiny_patch4_window7_224_ms_in1k.pth",
    ).to(config.device)

    count_parameters(model)

    # -------------------- 数据 --------------------
    albumentation = [
        A.Blur(p=0.01),
        A.MedianBlur(p=0.01),
        A.CLAHE(p=0.01),
        A.RandomBrightnessContrast(p=0.0),
        A.ImageCompression(quality_range=(75, 100), p=0.0),
    ]

    test_transform = model.desired_transform()
    train_transform = T.Compose(
        [
            *test_transform.transforms[:2],
            T.RGB(),
            np.array,
            lambda img, c=A.Compose(albumentation): c(image=img)["image"],
            T.ToTensor(),
            RandomPerspective(**config.perspective.model_dump()),
            T.RandomVerticalFlip(),
            T.RandomHorizontalFlip(),
        ]
    )

    train_dataset = WatchSet(
        root=config.data_root, download=False, transform=train_transform, split="train"
    )
    val_dataset = WatchSet(
        root=config.data_root, download=False, transform=test_transform, split="test"
    )
    sampler = None
    # HierarchicalSampler(
    #     labels,
    #     config.train_loader.batch_size,
    #     samples_per_class=1,
    #     super_classes_per_batch=4,
    #     batches_per_super_tuple=config.train_loader.batch_size // 32,
    #     outer_label=0,
    #     inner_label=1,
    # )

    log_root = config.log_dir / make_exp_name()
    record_keeper, _, _ = LP.get_record_keeper(log_root / "record", log_root)
    hooks = LP.get_hook_container(record_keeper)
    assert isinstance(hooks, LP.HookContainer)
    model_folder = log_root / "checkpoints"

    # -------------------- 损失函数 --------------------
    arcface_loss = ArcFaceLoss(
        num_classes=train_dataset.num_classes[1], embedding_size=config.emb_dim
    ).to(config.device)

    # triplet_loss = TripletMarginLoss(margin=0.1).to(config.device)
    loss_funcs = dict(metric_loss=arcface_loss)

    trunk_optimizer = torch.optim.Adam(model.backbone.parameters(), lr=config.lr)
    embed_optimizer = torch.optim.Adam(model.embedding.parameters(), lr=config.lr)

    models = {"trunk": model.backbone, "embedder": model.embedding}
    # models = {"trunk": model}
    optimizers = {
        "trunk_optimizer": trunk_optimizer,
        "embedder_optimizer": embed_optimizer,
    }
    # optimizers = {"trunk_optimizer": optimizer}

    # -------------------- 训练循环 --------------------
    tester = WithSameParentLabelTester(
        batch_size=config.test_loader.batch_size,
        dataloader_num_workers=config.test_loader.num_workers,
        data_device=config.device,
        label_hierarchy_level=0,
        accuracy_calculator=AccuracyCalculator(
            k="max_bin_count",
            exclude=("AMI", "NMI"),
            knn_func=CustomKNN(
                distance=LpDistance(),
                batch_size=config.test_loader.batch_size,
            ),
        ),
        end_of_testing_hook=hooks.end_of_testing_hook,
    )
    dataset_dict = {"train": train_dataset, "val": val_dataset}
    end_of_epoch_hook = hooks.end_of_epoch_hook(
        tester, dataset_dict, model_folder, splits_to_eval=[("val", ["train"])]
    )
    trainer = MetricLossOnly(
        models,
        optimizers,
        config.train_loader.batch_size,
        loss_funcs,
        train_dataset,
        data_device=config.device,
        sampler=sampler,
        # freeze_trunk_batchnorm=True,
        dataloader_num_workers=config.train_loader.num_workers,
        label_hierarchy_level=0,
        end_of_iteration_hook=hooks.end_of_iteration_hook,
        end_of_epoch_hook=end_of_epoch_hook,
    )
    trainer.train(num_epochs=config.epochs)
    print("🎯 训练完成！")


if __name__ == "__main__":
    config = Config(_cli_parse_args=True)  # type: ignore
    print_train_info(config)
    main()
