import torch.nn as nn


class LossGroup(nn.Module):
    def __init__(
        self, losses: dict[str, nn.Module], weight: dict[str, float] | None = None
    ) -> None:
        super().__init__()
        self.losses = nn.ModuleDict(losses)
        self.weight = weight or {}

    def __call__(self, *args, **kwargs):
        return sum(
            self.weight.get(k, 1.0) * f(*args, **kwargs) for k, f in self.losses.items()
        )
