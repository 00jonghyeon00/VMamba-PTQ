from functools import partial

import torch
from torch.nn import functional as F

from vmamba_imports import LayerNorm2d, cross_merge_fn, cross_scan_fn, selective_scan_fn
from ptq.convert import prepare, quantize_weights, replace_gelu, set_mode
from ptq.quantizer import quantize_weight
from .compile import (depthwise_kernel, output_kernel, pack_kernel, lut_kernel,
                      scan_output_kernel, scan_pack_kernel, transpose_kernel)


class Projection:
    def __init__(self, target, module, stats, gemms, integer):
        w = target['parameter'].detach()
        self.special = target['kind'] == 'SS2D projection'
        self.head = target['kind'] == 'Linear'
        self.depthwise = isinstance(module, torch.nn.Conv2d) and module.groups == module.in_channels
        self.k, self.stride, self.pad = 1, 1, 0
        if isinstance(module, torch.nn.Conv2d):
            self.k, self.stride, self.pad = module.kernel_size[0], module.stride[0], module.padding[0]
            assert module.dilation == (1, 1) and (module.groups == 1 or self.depthwise)
            assert not self.depthwise or (self.k, self.stride, self.pad) == (3, 1, 1)
        self.integer = integer
        self.sx, self.zp = stats['scale'], stats['zero_point']
        self.groups = w.shape[0] if self.special else 1
        self.outputs = w.shape[1] if self.special else w.shape[0]
        self.matmul = gemms[int(self.special)]
        bias = None if self.special else module.bias
        self.bias = w.new_zeros(self.groups, self.outputs) if bias is None else bias.detach().reshape(1, -1)
        if integer:
            w, scale = quantize_weight(w, target['reduce_dims'])
            self.scale = scale.reshape(self.groups, self.outputs) * self.sx
        else:
            w = w.half()
            self.scale = torch.ones_like(self.bias)
        if self.depthwise:
            self.weight = w[:, 0].permute(1, 2, 0).contiguous()
        else:
            if w.ndim == 4:
                w = w.permute(0, 2, 3, 1)
            w = w.reshape(self.groups, self.outputs, -1)
            self.correction = torch.zeros_like(self.bias, dtype=torch.int32)
            if integer:
                # cuBLAS uses signed inputs. Restore (qA - zp) from (qA - 128).
                self.correction = w.sum(dim=-1, dtype=torch.int32) * (128 - self.zp)
                assert w.shape[-1] * 255 * 127 < 2**31
            self.weight = F.pad(w, (0, -w.shape[-1] % 16, 0, -self.outputs % 4)).contiguous()

    def __call__(self, x):
        if self.special:
            batch, _, length = x.shape
            x = x.reshape(batch, self.groups, -1, length).permute(1, 0, 3, 2)
        elif self.head:
            x = x[:, None, None, :]
        else:
            x = x.permute(0, 2, 3, 1)
        if not self.integer:
            x = x.contiguous()
        b, h, w, c = x.shape
        k, stride, pad = (1, 1, 0) if self.depthwise else (self.k, self.stride, self.pad)
        oh, ow = (h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1
        width = c if self.depthwise else self.weight.shape[2]
        flat = k == 1 and stride == 1 and pad == 0 and c == width
        quant = (self.sx, self.zp) if self.integer else None
        if self.special and self.integer:
            packed = x.new_empty((b, h, w, width), dtype=torch.int8)
            aligned = x.data_ptr() % (4 * x.element_size()) == 0
            scan_pack_kernel(b, c, width, length, str(x.dtype).split('.')[-1], aligned, quant)(
                x.permute(1, 0, 3, 2), packed, self.sx, self.zp)
        elif flat and x.dtype == self.weight.dtype:
            packed = x
        else:
            packed = x.new_empty((b, oh, ow, width), dtype=self.weight.dtype)
            aligned = x.is_contiguous() and x.data_ptr() % (4 * x.element_size()) == 0
            pack_kernel(k, stride, pad, str(x.dtype).split('.')[-1], self.integer, flat,
                        None if aligned else x.stride(),
                        (h, w, c, oh, ow, width) if self.integer else None, quant)(
                x, packed, self.sx, self.zp)
        if self.depthwise:
            out = torch.empty_like(packed, dtype=torch.float16)
            aligned = packed.data_ptr() % 4 == 0 and self.bias.data_ptr() % 16 == 0
            shape = (h, w, c) if self.integer and aligned else None
            depthwise_kernel(self.integer, shape)(packed, self.weight, self.scale.flatten(), self.bias.flatten(), out, self.zp)
        else:
            a = packed.view(self.groups, -1, width)
            channel_major = self.special and self.integer and self.outputs > width and length % 4 == 0
            rows, cols = a.shape[1], self.weight.shape[1]
            if channel_major:
                rows, cols = cols, rows
            acc = x.new_empty((self.groups, rows, cols), dtype=torch.int32 if self.integer else torch.float32)
            if channel_major:
                # W @ A.T leaves spatial positions contiguous for Selective Scan.
                self.matmul(self.weight, a, acc, False, True)
            elif self.special:
                self.matmul(a, self.weight, acc, False, True)
            else:
                self.matmul(a[0], self.weight[0], acc[0], False, True)
            if self.special and self.integer:
                out = x.new_empty((batch, self.groups, self.outputs, length), dtype=torch.float16)
                padded = self.weight.shape[1]
                layout = (padded, batch, length) if channel_major else (batch, length, padded)
                acc = acc.view(self.groups, *layout)
                reverse = channel_major and acc.nbytes > 96 * 1024**2
                scan_output_kernel(self.groups, self.outputs, padded, length, channel_major, reverse)(
                    acc, self.correction, self.scale, self.bias, out)
                return out.view(batch, -1, length)
            out = x.new_empty((self.groups, a.shape[1], self.outputs), dtype=torch.float16)
            shape = None
            if self.integer and self.bias.data_ptr() % 16 == 0:
                shape = (self.groups, self.outputs, acc.shape[2])
            # Visit the tail first when the int32 accumulator exceeds the RTX 5090 L2 capacity.
            reverse = self.integer and acc.nbytes > 96 * 1024**2
            output_kernel(self.integer, shape, reverse)(acc, self.correction, self.scale, self.bias, out)
            out = out.view(b, oh, ow, self.outputs)
        if self.special:
            return out.permute(1, 0, 3, 2).reshape(batch, -1, length).contiguous()
        if self.head:
            return out.view(b, self.outputs)
        return out.permute(0, 3, 1, 2)


def scan_core(op, xproj, dtproj, x, *, strided_bc=False):
    # Adapted from VMamba forward_corev2 (MIT) for the hybrid projection layouts.
    b, d, h, w = x.shape
    g, r, n, length = op.k_group, op.dt_rank, op.d_state, h * w
    if strided_bc and not x.is_contiguous() and x.is_contiguous(memory_format=torch.channels_last):
        src = x.permute(0, 2, 3, 1).view(b, length, d)
        dst = x.new_empty((b, d, length))
        transpose_kernel(length, d, str(x.dtype).split('.')[-1])(src, dst)
        x = dst.view(b, d, h, w)
    xs = cross_scan_fn(x, in_channel_first=True, out_channel_first=True, scans=0, force_torch=False)
    xs = xs.view(b, -1, length)
    parts = xproj(xs).view(b, g, -1, length)
    dt, bs, cs = parts.split([r, n, n], dim=2)
    dt = dtproj(dt.contiguous().view(b, -1, length))
    if not strided_bc:
        bs, cs = bs.contiguous(), cs.contiguous()
    ys = selective_scan_fn(xs, dt, -op.A_logs.float().exp(), bs, cs,
                           op.Ds.float(), op.dt_projs_bias.view(-1).float(), True, True, backend='oflex')
    # LayerNorm2d consumes contiguous spatial rows of channels.
    merge_channels_last = strided_bc and isinstance(op.out_norm, LayerNorm2d)
    y = cross_merge_fn(ys.view(b, g, d, h, w), in_channel_first=not merge_channels_last, out_channel_first=True,
                       scans=0, force_torch=False)
    if merge_channels_last:
        y = y.transpose(1, 2)
    return op.out_norm(y.view(b, d, h, w)).to(x.dtype)


def apply_lut(module, x):
    channels_last = x.is_contiguous(memory_format=torch.channels_last)
    src = x.permute(0, 2, 3, 1) if channels_last else x.contiguous()
    out = torch.empty_like(src)
    lut_kernel(str(x.dtype).split('.')[-1])(src.view(-1), module.table, module.alpha, module.beta,
                                            module.h, out.view(-1))
    return out.permute(0, 3, 1, 2) if channels_last else out


def configure(model, mode, stats, gelu, gemms, inspect_op=None):
    if mode == 'torch_fp16':
        return {}
    if mode not in ('torch_qdq', 'tvm_fp16', 'tvm_w8a8'):
        raise ValueError(f'Unknown inference mode: {mode}')
    targets = prepare(model)
    assert targets.keys() == stats.keys()
    integer = mode in ('torch_qdq', 'tvm_w8a8')
    replace_gelu(model, gelu['layers'], gelu['knots'])
    if mode.startswith('tvm_'):
        assert gelu['knots'] == 1024
        for name in gelu['layers']:
            lut = model.get_submodule(name)
            lut.forward = partial(apply_lut, lut)
    if mode == 'torch_qdq':
        for name, target in targets.items():
            obs = target['observer']
            obs.scale = torch.tensor(stats[name]['scale'], device='cuda')
            obs.zero_point = torch.tensor(stats[name]['zero_point'], device='cuda', dtype=torch.float32)
            obs.frozen = True
        quantize_weights(targets)
        set_mode(targets, 'quantize')
        return targets
    ops = {}
    for name, target in targets.items():
        if target['kind'] == 'SS2D projection':
            module = model.get_submodule(name.rsplit('.', 1)[0])
        else:
            module = model.get_submodule(name)
            target['hook'].remove()
        ops[name] = Projection(target, module, stats[name], gemms, integer)
        if inspect_op is not None:
            ops[name] = inspect_op(name, target, module, ops[name])
        if target['kind'] != 'SS2D projection':
            module.forward = ops[name]
    for name in ops:
        if name.endswith('.x_proj_weight'):
            prefix = name.rsplit('.', 1)[0]
            module = model.get_submodule(prefix)
            module.forward_core = partial(scan_core, module, ops[name], ops[prefix + '.dt_projs_weight'],
                                          strided_bc=integer)
    return ops
