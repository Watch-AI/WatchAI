import pytest

from watchai.dataset import WatchSet


@pytest.mark.parametrize("split", ["train", "test", "train+test"])
def test_shape(split: str):
    dataset = WatchSet(root="data/raw", download=False, split=split)
    assert dataset.labels.ndim == 2
    assert dataset.labels.shape[0] > 0
    assert dataset.labels.shape[-1] == 2


def test_query_in_reference():
    train_dataset = WatchSet(root="data/raw", download=False, split="train")
    val_dataset = WatchSet(root="data/raw", download=False, split="test")

    train_classes = set(train_dataset.labels[:, 1])
    val_classes = set(val_dataset.labels[:, 1])

    assert not (val_classes - train_classes)
