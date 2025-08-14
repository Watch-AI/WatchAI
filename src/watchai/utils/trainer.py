from pytorch_metric_learning.trainers import MetricLossOnly
from watchai.utils.loss import LossGroup


class HierchicalMetricLossOnly(MetricLossOnly):
    def __init__(
        self,
        models,
        optimizers,
        batch_size,
        loss_funcs,
        dataset,
        mining_funcs=None,
        iterations_per_epoch=None,
        data_device=None,
        dtype=None,
        loss_weights=None,
        sampler=None,
        collate_fn=None,
        lr_schedulers=None,
        gradient_clippers=None,
        freeze_these=...,
        freeze_trunk_batchnorm=False,
        loss_hierarchy_level: dict[str, int] | None = None,
        dataloader_num_workers=2,
        data_and_label_getter=None,
        dataset_labels=None,
        set_min_label_to_zero=False,
        end_of_iteration_hook=None,
        end_of_epoch_hook=None,
    ):
        super().__init__(
            models,
            optimizers,
            batch_size,
            {"metric_loss": LossGroup(loss_funcs, loss_weights)},
            dataset,
            mining_funcs,
            iterations_per_epoch,
            data_device,
            dtype,
            None,
            sampler,
            collate_fn,
            lr_schedulers,
            gradient_clippers,
            freeze_these,
            freeze_trunk_batchnorm,
            "all",
            dataloader_num_workers,
            data_and_label_getter,
            dataset_labels,
            set_min_label_to_zero,
            end_of_iteration_hook,
            end_of_epoch_hook,
        )
        self.loss_hierarchy_level = loss_hierarchy_level or {}

    def maybe_get_metric_loss(self, embeddings, labels, indices_tuple):
        g: LossGroup = self.loss_funcs["metric_loss"]
        return sum(
            g.weight.get(k, 1.0)
            * f(
                embeddings,
                labels[:, self.loss_hierarchy_level.get(k, 0)],
                indices_tuple,
            )
            for k, f in g.losses.items()
        )
