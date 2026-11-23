import torch

from .quantizer import activation_qdq, activation_qparams, check_finite


class MinMaxObserver:
    def __init__(self):
        self.minimum = self.maximum = None
        self.scale = self.zero_point = None
        self.mode = 'off'
        self.frozen = False
        self.observe_calls = self.quantize_calls = 0
        self.input_shape = self.input_dtype = None

    def update(self, x):
        if self.frozen:
            raise RuntimeError('Observer is frozen')
        check_finite(x)
        low, high = torch.aminmax(x.detach().float())
        self.minimum = low if self.minimum is None else torch.minimum(self.minimum, low)
        self.maximum = high if self.maximum is None else torch.maximum(self.maximum, high)
        self.observe_calls += 1

    def freeze(self):
        if self.minimum is None:
            raise RuntimeError('Cannot freeze an unobserved operation')
        self.scale, self.zero_point = activation_qparams(self.minimum, self.maximum)
        self.frozen = True
        self.mode = 'off'

    def __call__(self, x):
        if self.input_shape is None or (self.mode == 'observe' and self.observe_calls == 0):
            self.input_shape, self.input_dtype = list(x.shape), str(x.dtype)
        if self.mode == 'observe':
            self.update(x)
        elif self.mode == 'quantize':
            if not self.frozen:
                raise RuntimeError('Calibration must be frozen before quantization')
            self.quantize_calls += 1
            return activation_qdq(x, self.scale, self.zero_point)
        elif self.mode != 'off':
            raise ValueError(self.mode)
        return x

    def statistics(self):
        if not self.frozen:
            raise RuntimeError('Statistics are not finalized')
        return dict(min=float(self.minimum), max=float(self.maximum), scale=float(self.scale),
                    zero_point=int(self.zero_point), observe_calls=self.observe_calls,
                    input_shape=self.input_shape, input_dtype=self.input_dtype, frozen=self.frozen)
