from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .observer import MinMaxObserver
from .quantizer import quantize_weight
from .gelu_lut import GELULUT


def replace_gelu(model, ranges, knots):
    modules = {name: module for name, module in model.named_modules() if isinstance(module, nn.GELU)}
    if set(modules) != set(ranges) or any(m.approximate != 'none' for m in modules.values()):
        raise ValueError('LUT ranges must match all exact GELU modules')
    device = next(model.parameters()).device
    for name, stats in ranges.items():
        model.set_submodule(name, GELULUT(stats['min'], stats['max'], knots).to(device).eval())


def projection_core(op, x, x_observer, dt_observer):
    # Adapted from VMamba forward_corev2 (MIT). Observe only the two projection inputs.
    from vmamba_imports import cross_scan_fn, cross_merge_fn, selective_scan_fn

    batch, dim, height, width = x.shape
    groups, rank, state, length = op.k_group, op.dt_rank, op.d_state, height * width
    xs = cross_scan_fn(x, in_channel_first=True, out_channel_first=True, scans=0, force_torch=False)
    x_input = x_observer(xs.view(batch, -1, length))
    x_dbl = F.conv1d(x_input, op.x_proj_weight.view(-1, dim, 1), groups=groups)
    dts, Bs, Cs = torch.split(x_dbl.view(batch, groups, -1, length), [rank, state, state], dim=2)
    dt_input = dt_observer(dts.contiguous().view(batch, -1, length))
    dts = F.conv1d(dt_input, op.dt_projs_weight.view(groups * dim, -1, 1), groups=groups)
    # The scan's direct xs branch remains original; only the projection input is quantized.
    xs = xs.view(batch, -1, length)
    dts = dts.contiguous().view(batch, -1, length)
    As = -op.A_logs.float().exp()
    Ds = op.Ds.float()
    Bs = Bs.contiguous().view(batch, groups, state, length)
    Cs = Cs.contiguous().view(batch, groups, state, length)
    delta_bias = op.dt_projs_bias.view(-1).float()
    ys = selective_scan_fn(xs, dts, As, Bs, Cs, Ds, delta_bias, True, True, backend=None)
    ys = ys.view(batch, groups, -1, height, width)
    y = cross_merge_fn(ys, in_channel_first=True, out_channel_first=True, scans=0, force_torch=False)
    y = op.out_norm(y.view(batch, -1, height, width))
    return y.to(x.dtype)


def prepare(model, quantize_head=True):
    from vmamba_imports import Linear2d, SS2D

    targets = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            if name == 'classifier.head' and not quantize_head:
                continue
            observer = MinMaxObserver()
            kind = 'Linear2d' if isinstance(module, Linear2d) else type(module).__name__
            operation = 'F.conv2d' if kind in ['Linear2d', 'Conv2d'] else 'F.linear'
            targets[name] = dict(parameter=module.weight, parameter_name=name + '.weight',
                                 reduce_dims=tuple(range(1, module.weight.ndim)),
                                 kind=kind, operation=operation, observer=observer, weight_quantized=False)
            def input_hook(mod, inputs, observer=observer):
                return (observer(inputs[0]), *inputs[1:])
            targets[name]['hook'] = module.register_forward_pre_hook(input_hook)
        elif isinstance(module, SS2D):
            core = module.forward_core
            if not (isinstance(core, partial) and core.func.__name__ == 'forward_corev2'
                    and core.keywords == dict(force_fp32=False, no_einsum=True)
                    and module.channel_first and module.disable_z and module.k_group == 4
                    and not hasattr(module, 'x_proj_bias')):
                raise ValueError('Only the verified v05_noz cross2d path is supported: ' + name)
            observers = []
            for attr in ['x_proj_weight', 'dt_projs_weight']:
                observer = MinMaxObserver()
                observers.append(observer)
                key = name + '.' + attr
                targets[key] = dict(parameter=getattr(module, attr), parameter_name=key,
                                    reduce_dims=(2,), kind='SS2D projection', operation='F.conv1d(groups=4)',
                                    observer=observer, weight_quantized=False)
            module.forward_core = partial(projection_core, module, x_observer=observers[0], dt_observer=observers[1])
    if len({id(t['parameter']) for t in targets.values()}) != len(targets):
        raise ValueError('A weight was targeted more than once')
    return targets


def set_mode(targets, mode):
    if mode not in ['off', 'observe', 'quantize']:
        raise ValueError(mode)
    if mode == 'observe' and any(t['weight_quantized'] for t in targets.values()):
        raise RuntimeError('Calibration requires original floating point weights')
    for target in targets.values():
        observer = target['observer']
        if mode == 'observe' and observer.frozen:
            raise RuntimeError('Calibration is already frozen')
        if mode == 'quantize' and not observer.frozen:
            raise RuntimeError('Calibration is not frozen')
        observer.mode = mode


@torch.no_grad()
def quantize_weights(targets):
    if any(t['weight_quantized'] for t in targets.values()):
        raise RuntimeError('Weights have already been quantized')
    for target in targets.values():
        weight = target['parameter']
        qweight, scale = quantize_weight(weight, target['reduce_dims'])
        target['scale_shape'] = list(scale.shape)
        target['integer_range'] = [int(qweight.min()), int(qweight.max())]
        weight.copy_((qweight.float() * scale).to(weight.dtype))
        target['weight_quantized'] = True


def coverage(model, targets):
    total = sum(p.numel() for p in model.parameters())
    count = sum(t['parameter'].numel() for t in targets.values() if t['weight_quantized'])
    targeted = {t['parameter_name'] for t in targets.values()}
    excluded = []
    for name, parameter in model.named_parameters():
        if name in targeted:
            continue
        reason = ('unquantized bias' if 'bias' in name else
                  'Selective Scan parameter' if name.endswith(('A_logs', 'Ds')) else
                  'classifier excluded by explicit policy' if name == 'classifier.head.weight' else
                  'normalization parameter')
        excluded.append(dict(parameter_name=name, shape=list(parameter.shape), reason=reason))
    operations = []
    for name, target in targets.items():
        obs = target['observer']
        operations.append(dict(name=name, weight_parameter=target['parameter_name'],
                               weight_shape=list(target['parameter'].shape),
                               scale_shape=target.get('scale_shape'), reduce_dims=target['reduce_dims'],
                               kind=target['kind'], operation=target['operation'],
                               activation_shape=obs.input_shape, activation_dtype=obs.input_dtype,
                               weight_quantized=target['weight_quantized'],
                               activation_quantized=obs.mode == 'quantize',
                               observer_calls=obs.observe_calls, activation_qdq_calls=obs.quantize_calls))
    return dict(total_model_parameters=total, quantized_weight_parameters=count,
                quantized_parameter_ratio=count/total,
                quantized_linear_conv_count=sum(t['weight_quantized'] and t['kind'] != 'SS2D projection' for t in targets.values()),
                quantized_special_projection_count=sum(t['weight_quantized'] and t['kind'] == 'SS2D projection' for t in targets.values()),
                activation_observer_count=len(targets), operations=operations, excluded_parameters=excluded,
                excluded_operations=['Selective Scan CUDA kernel', 'LayerNorm', 'SiLU', 'GELU',
                                     'residual additions', 'cross scan/merge', 'pooling'])
