def test_load_weight():
    import torch

    from watchai.models.backbone import SwinEmbedder

    ours = SwinEmbedder(
        emb_dim=256,
        model_name="swin_tiny_patch4_window7_224",
        checkpoint_path="model/swin_tiny_patch4_window7_224_ms_in1k.pth",
    )
    d = torch.load("model/swin_tiny_patch4_window7_224_ms_in1k.pth", weights_only=True)
    for name, p in ours.backbone.named_parameters():
        assert torch.all(d[name] == p), f"{name} not properly loaded"
