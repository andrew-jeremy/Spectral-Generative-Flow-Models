import torch
from sgfm.wavelets import dwt2_flat, idwt2_flat


def test_haar_roundtrip():
    x = torch.rand(4, 1, 8, 8)
    c, spec = dwt2_flat(x, levels=3)
    xr = idwt2_flat(c, spec)
    assert torch.max(torch.abs(x - xr)).item() < 1e-6
