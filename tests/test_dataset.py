
def test_query_in_reference():
    from watchai.dataset import WatchSet

    train_dataset = WatchSet(root="data/raw", download=False, split="train")
    val_dataset = WatchSet(root="data/raw", download=False, split="test")

    train_classes = set(train_dataset.labels[:, 1])
    val_classes = set(val_dataset.labels[:, 1])

    assert not (val_classes - train_classes)
