from pathlib import Path

import albumentations as A
import numpy as np
import pytorch_metric_learning.utils.logging_presets as LP
import torch
import torch.nn as nn
from pytorch_metric_learning import distances, losses, miners
from pytorch_metric_learning.testers import WithSameParentLabelTester
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator
from pytorch_metric_learning.utils.inference import CustomKNN
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.transforms import v2 as T

from watchai.dataset import WatchSet
from watchai.dataset.transforms import RandomPerspective
from watchai.models.backbone import SwinEmbedder
from watchai.settings import Config
from watchai.utils.train_utils import count_parameters, make_exp_name, print_train_info
from watchai.utils.trainer import HierchicalMetricLossOnly


def main():
    # -------------------- 模型 --------------------
    model = SwinEmbedder(
        emb_dim=config.emb_dim,
        model_name=config.model_name,
        checkpoint_path="model/convnextv2_base.fcmae_ft_in22k_in1k_384.bin",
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
    # coarse loss
    arcface_loss = losses.ArcFaceLoss(
        num_classes=train_dataset.num_classes[1], embedding_size=config.emb_dim
    ).to(config.device)
    setattr(arcface_loss, "label_hierarchy_level", 1)

    # fine-grained loss
    circle_loss = losses.CircleLoss().to(config.device)
    setattr(arcface_loss, "label_hierarchy_level", 0)

    loss_funcs = dict(arcface_loss=arcface_loss, circle_loss=circle_loss)

    trunk_optimizer = torch.optim.Adam(model.backbone.parameters(), lr=0.1 * config.lr, weight_decay=config.weight_decay)
    embed_optimizer = torch.optim.Adam(model.embedding.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_optimizer = torch.optim.Adam(arcface_loss.parameters(), lr=config.lr)

    models = {"trunk": model.backbone, "embedder": model.embedding}
    # models = {"trunk": model}
    optimizers = {
        "trunk_optimizer": trunk_optimizer,
        "embedder_optimizer": embed_optimizer,
        "metric_loss_optimizer": loss_optimizer,
    }
    schedulers = {
        "trunk_scheduler_by_epoch": CosineAnnealingLR(trunk_optimizer, config.epochs, 0.01 * config.lr),
        "embedder_scheduler_by_epoch": CosineAnnealingLR(embed_optimizer, config.epochs, 0.01 * config.lr),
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
                distance=distances.CosineSimilarity(),
                batch_size=config.test_loader.batch_size,
            ),
        ),
        end_of_testing_hook=hooks.end_of_testing_hook,
    )
    dataset_dict = {"train": train_dataset, "val": val_dataset}
    end_of_epoch_hook = hooks.end_of_epoch_hook(
        tester, dataset_dict, model_folder, splits_to_eval=[("val", ["train"])]
    )
    trainer = HierchicalMetricLossOnly(
        models,
        optimizers,
        config.train_loader.batch_size,
        loss_funcs,
        train_dataset,
        data_device=config.device,
        sampler=sampler,
        lr_schedulers=schedulers,
        # freeze_these=("trunk",),
        # freeze_trunk_batchnorm=True,
        dataloader_num_workers=config.train_loader.num_workers,
        loss_hierarchy_level=dict(arcface_loss=1, circle_loss=0),
        end_of_iteration_hook=hooks.end_of_iteration_hook,
        end_of_epoch_hook=end_of_epoch_hook,
    )
    trainer.train(num_epochs=config.epochs)
    print("🎯 训练完成！")


if __name__ == "__main__":
    config = Config(_cli_parse_args=True)  # type: ignore
    print_train_info(config)
    main()
