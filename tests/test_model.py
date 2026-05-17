import torch
from med3d.models.unet3d import UNet3D


def test_unet3d_forward_shape():
    model = UNet3D(in_channels=1, out_channels=2, base_channels=8, depth=3)
    x = torch.randn(1, 1, 32, 32, 32)
    y = model(x)
    assert y.shape == (1, 2, 32, 32, 32)
