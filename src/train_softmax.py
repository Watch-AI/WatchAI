from pathlib import Path

import pytorch_metric_learning.utils.logging_presets as LP
import torch
import torch.nn as nn
from pytorch_metric_learning import distances, losses, samplers
from pytorch_metric_learning.testers import WithSameParentLabelTester
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator
from pytorch_metric_learning.utils.inference import CustomKNN
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.transforms import v2 as T

from watchai.dataset import WatchSet, augwrapper
from watchai.models.backbone import SwinEmbedder
from watchai.settings import Config
from watchai.utils.train_utils import count_parameters, make_exp_name, print_train_info
from watchai.utils.trainer import HierchicalTrainWithClassifier


def get_simclr_pipeline_transform(size: int | tuple[int, int], s: float = 1):
    """Return a set of data augmentation transformations as described in the SimCLR paper."""
    size = (size, size) if isinstance(size, (int, float)) else size
    color_jitter = T.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)
    rand_affine = T.RandomAffine(**config.perspective.model_dump())
    kernel_size = lambda size: int(0.05 * size) * 2 + 1  # noqa: E731
    data_transforms = T.Compose(
        [
            T.RandomResizedCrop(size=size),
            T.RandomHorizontalFlip(),
            T.RandomApply([rand_affine], p=0.5),
            T.RandomApply([color_jitter], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.GaussianBlur(kernel_size=(kernel_size(size[0]), kernel_size(size[1]))),
            T.ToTensor(),
        ]
    )
    return data_transforms


def main():
    # -------------------- 模型 --------------------
    model = SwinEmbedder(
        emb_dim=config.emb_dim,
        model_name=config.model_name,
        checkpoint_path="model/convnextv2_tiny.fcmae_ft_in22k_in1k_384.bin",
        num_classes=78,
    ).to(config.device)

    count_parameters(model)

    # -------------------- 数据 --------------------
    test_transform = model.desired_transform()
    train_transform = test_transform
    pos_transform = get_simclr_pipeline_transform(
        getattr(train_transform.transforms[0], "size"), config.simclr.s
    )

    train_dataset = augwrapper(
        WatchSet(
            root=config.data_root,
            download=False,
            transform=train_transform,
            split="train",
        ),
        transform=pos_transform,
    )
    val_dataset = WatchSet(
        root=config.data_root, download=False, transform=test_transform, split="test"
    )
    assert isinstance(train_dataset.dataset, WatchSet)

    sampler = samplers.MPerClassSampler(
        train_dataset.labels[:, 0].tolist(),
        m=2,
        batch_size=config.train_loader.batch_size,
    )

    log_root = config.log_dir / make_exp_name()
    record_keeper, _, _ = LP.get_record_keeper(log_root / "record", log_root)
    hooks = LP.get_hook_container(record_keeper)
    assert isinstance(hooks, LP.HookContainer)
    model_folder = log_root / "checkpoints"

    # -------------------- 损失函数 --------------------
    # coarse loss
    arcface_loss = losses.ArcFaceLoss(
        num_classes=train_dataset.dataset.num_classes[1], embedding_size=config.emb_dim
    ).to(config.device)

    # fine-grained loss
    circle_loss = losses.CircleLoss().to(config.device)
    if config.use_dp:
        circle_loss = nn.DataParallel(circle_loss)

    loss_funcs = dict(classifier_loss=arcface_loss, metric_loss=circle_loss)

    models = {
        "trunk": model.backbone,
        "embedder": model.embedding,
        "classifier": model.classifier,
    }
    if config.use_dp:
        models = {k: nn.DataParallel(v) for k, v in models.items()}

    trunk_optimizer = torch.optim.Adam(
        models["trunk"].parameters(),
        lr=0.1 * config.lr,
        weight_decay=config.weight_decay,
    )
    embed_optimizer = torch.optim.Adam(
        models["embedder"].parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    loss_optimizer = torch.optim.Adam(arcface_loss.parameters(), lr=config.lr)
    classifier_optimizer = torch.optim.AdamW(
        model.classifier.parameters(), lr=config.lr
    )
    optimizers = {
        "trunk_optimizer": trunk_optimizer,
        "embedder_optimizer": embed_optimizer,
        "metric_loss_optimizer": loss_optimizer,
        "classifier_optimizer": classifier_optimizer,
    }
    schedulers = {
        "trunk_scheduler_by_epoch": CosineAnnealingLR(
            trunk_optimizer, config.epochs, 0.01 * config.lr
        ),
        "embedder_scheduler_by_epoch": CosineAnnealingLR(
            embed_optimizer, config.epochs, 0.01 * config.lr
        ),
        "metric_loss_scheduler_by_epoch": CosineAnnealingLR(
            loss_optimizer, config.epochs, 0.01 * config.lr
        ),
        "classifier_scheduler_by_epoch": CosineAnnealingLR(
            classifier_optimizer, config.epochs, 0.01 * config.lr
        ),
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
    dataset_dict = {"train": train_dataset.dataset, "val": val_dataset}
    end_of_epoch_hook = hooks.end_of_epoch_hook(
        tester, dataset_dict, model_folder, splits_to_eval=[("val", ["train"])]
    )
    trainer = HierchicalTrainWithClassifier(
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
        # loss_weights=dict(classifier_loss=0.2, metric_loss=0.8),
        dataloader_num_workers=config.train_loader.num_workers,
        loss_hierarchy_level=dict(classifier_loss=1, metric_loss=0),
        end_of_iteration_hook=hooks.end_of_iteration_hook,
        end_of_epoch_hook=end_of_epoch_hook,
    )
    trainer.train(num_epochs=config.epochs)
    print("🎯 训练完成！")


if __name__ == "__main__":
    config = Config(_cli_parse_args=True)  # type: ignore
    print_train_info(config)
    main()
