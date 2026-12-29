"""TF32 products (use_tf32) and the split product that keeps the precision-sensitive layers at ~32-bit precision."""
import pytest
import torch
from torch import nn

from general_modules.config_validation import validate_config
from model import ucae
from model.ucae import _tf32_head, exact_linear
from training_profiles.setup import set_matmul_precision


def test_tf32_head_keeps_ten_mantissa_bits():
    x = torch.randn(1000) * 1e3
    h = _tf32_head(x)
    assert (h.view(torch.int32) & 8191).eq(0).all()                       # low 13 bits cleared
    assert ((x - h).abs() <= x.abs() * 2.0 ** -10).all()                  # head within one TF32 ulp, toward 0
    assert torch.equal(torch.sign(h[h != 0]), torch.sign(x[h != 0]))


def test_split_sum_reproduces_the_product_in_float64():
    """xh Wh + xh Wl + xl Wh, each term computed in float64 from TF32-rounded operands, is within ~2^-20 of x W."""
    torch.manual_seed(0)
    x, w = torch.randn(64, 128) * 10, torch.randn(144, 128) * 0.1
    xh, wh = _tf32_head(x), _tf32_head(w)
    xl, wl = x - xh, w - wh
    r = lambda t: _tf32_head(t).double()                                  # what a TF32 product sees (truncation)
    split = r(xh) @ r(wh).T + r(xh) @ r(wl).T + r(xl) @ r(wh).T
    exact = x.double() @ w.double().T
    plain_tf32 = r(x) @ r(w).T
    scale = (x.double().abs() @ w.double().abs().T)
    assert ((split - exact).abs() / scale).max() < 2.0 ** -19
    assert ((plain_tf32 - exact).abs() / scale).max() > 2.0 ** -14       # what the split avoids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_exact_linear_values_and_gradients_on_cuda():
    torch.manual_seed(1)
    lin = nn.Linear(128, 144).cuda()
    x = (torch.randn(256, 128, device='cuda') * 3).requires_grad_(True)
    ref_out = lin(x)
    g = torch.randn_like(ref_out)
    ref_grads = torch.autograd.grad(ref_out, (x, lin.weight, lin.bias), g)
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        assert set_matmul_precision({'use_tf32': True}, torch.device('cuda')) is True
        assert ucae.TF32_SPLIT and torch.backends.cuda.matmul.allow_tf32
        out = exact_linear(x, lin)
        grads = torch.autograd.grad(out, (x, lin.weight, lin.bias), g)
    finally:
        set_matmul_precision({'use_tf32': old}, torch.device('cuda'))
    assert torch.allclose(out, ref_out, rtol=0, atol=1e-4)
    for a, b in zip(grads, ref_grads):
        assert torch.allclose(a, b, rtol=1e-2, atol=1e-2)


def test_off_on_cpu_and_by_key():
    assert set_matmul_precision({}, torch.device('cpu')) is False
    assert not ucae.TF32_SPLIT and not torch.backends.cuda.matmul.allow_tf32
    lin = nn.Linear(4, 3)
    x = torch.randn(5, 4)
    assert torch.equal(exact_linear(x, lin), lin(x))
    if torch.cuda.is_available():
        assert set_matmul_precision({'use_tf32': False}, torch.device('cuda')) is False


def test_use_tf32_key_is_checked():
    base = dict(model='ucae', mode='train', gpu_ids=0, dataset_dir='d', datasets='a', modelpath='m.pth',
                log_file_dir='l.log')
    validate_config(dict(base, use_tf32=False))
    with pytest.raises(ValueError, match='use_tf32 must be true or false'):
        validate_config(dict(base, use_tf32=1))
