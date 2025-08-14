from typing import Callable


class LossGroup:
    def __init__(
        self, losses: dict[str, Callable], weight: dict[str, float] | None = None
    ) -> None:
        self.losses = losses
        self.weight = weight or {}

    def __call__(self, *args, **kwargs):
        return sum(
            self.weight.get(k, 1.0) * f(*args, **kwargs) for k, f in self.losses.items()
        )
