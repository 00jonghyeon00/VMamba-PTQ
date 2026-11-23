import torch


def check_finite(x):
    if not x.is_floating_point() or x.numel() == 0:
        raise ValueError('Expected a nonempty floating point tensor')
    torch._assert_async(torch.isfinite(x).all(), 'NaN/Inf in quantizer input')


def quantize_weight(weight, reduce_dims):
    check_finite(weight)
    w = weight.detach().float()
    scale = (w.abs().amax(dim=reduce_dims, keepdim=True) / 127).clamp_min(1e-8)
    qweight = (w / scale).round().clamp(-127, 127).to(torch.int8)
    return qweight, scale


def weight_qdq(weight, reduce_dims):
    qweight, scale = quantize_weight(weight, reduce_dims)
    return (qweight.float() * scale).to(weight.dtype)


def activation_qparams(x_min, x_max):
    low, high = x_min.detach().float(), x_max.detach().float()
    if low.numel() != 1 or high.numel() != 1:
        raise ValueError('Activation statistics must be scalar (per tensor)')
    check_finite(low)
    check_finite(high)
    torch._assert_async(low <= high, 'Minimum exceeds maximum')
    # Include zero: positive-only and negative-only tensors remain representable.
    low = torch.minimum(low, torch.zeros_like(low))
    high = torch.maximum(high, torch.zeros_like(high))
    scale = ((high - low) / 255).clamp_min(1e-8)
    check_finite(scale)
    zero_point = (-low / scale).round().clamp(0, 255)
    return scale, zero_point


def quantize_activation(x, scale, zero_point):
    check_finite(x)
    # Round before adding the integer zero point; all arithmetic is FP32.
    return ((x.float() / scale).round() + zero_point).clamp(0, 255).to(torch.uint8)


def activation_qdq(x, scale, zero_point):
    qx = quantize_activation(x, scale, zero_point)
    return ((qx.float() - zero_point) * scale).to(x.dtype)
