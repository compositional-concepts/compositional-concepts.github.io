from typing import Union, Dict

import numpy as np
import torch
import torch.nn as nn


class DictOfTensorMixin(nn.Module):
    def __init__(self, params_dict=None):
        super().__init__()
        if params_dict is None:
            params_dict = nn.ParameterDict()
        self.params_dict = params_dict

    @property
    def device(self):
        return next(iter(self.parameters())).device

    def _load_from_state_dict(
            self, state_dict, prefix, local_metadata,
            strict, missing_keys, unexpected_keys, error_msgs):
        def dfs_add(dest, keys, value):
            if len(keys) == 1:
                dest[keys[0]] = value
                return
            if keys[0] not in dest:
                dest[keys[0]] = nn.ParameterDict()
            dfs_add(dest[keys[0]], keys[1:], value)

        def load_dict(state_dict, prefix):
            out_dict = nn.ParameterDict()
            for key, value in state_dict.items():
                if key.startswith(prefix):
                    param_keys = key[len(prefix):].split('.')[1:]
                    dfs_add(out_dict, param_keys, value.clone())
            return out_dict

        self.params_dict = load_dict(state_dict, prefix + 'params_dict')
        self.params_dict.requires_grad_(False)


def _fit(data, last_n_dims=1, dtype=torch.float32, mode='limits',
         output_max=1., output_min=-1., range_eps=1e-4, fit_offset=True):
    assert mode in ['limits', 'gaussian']
    assert last_n_dims >= 0
    assert output_max > output_min

    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)
    if dtype is not None:
        data = data.type(dtype)

    dim = 1
    if last_n_dims > 0:
        dim = int(np.prod(data.shape[-last_n_dims:]))
    data = data.reshape(-1, dim)

    input_min, _ = data.min(axis=0)
    input_max, _ = data.max(axis=0)
    input_mean = data.mean(axis=0)
    input_std = data.std(axis=0)

    if mode == 'limits':
        if fit_offset:
            input_range = input_max - input_min
            ignore_dim = input_range < range_eps
            input_range[ignore_dim] = output_max - output_min
            scale = (output_max - output_min) / input_range
            offset = output_min - scale * input_min
            offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
        else:
            assert output_max > 0
            assert output_min < 0
            output_abs = min(abs(output_min), abs(output_max))
            input_abs = torch.maximum(torch.abs(input_min), torch.abs(input_max))
            ignore_dim = input_abs < range_eps
            input_abs[ignore_dim] = output_abs
            scale = output_abs / input_abs
            offset = torch.zeros_like(input_mean)
    elif mode == 'gaussian':
        ignore_dim = input_std < range_eps
        scale = input_std.clone()
        scale[ignore_dim] = 1
        scale = 1 / scale
        if fit_offset:
            offset = -input_mean * scale
        else:
            offset = torch.zeros_like(input_mean)

    this_params = nn.ParameterDict({
        'scale': scale,
        'offset': offset,
        'input_stats': nn.ParameterDict({
            'min': input_min,
            'max': input_max,
            'mean': input_mean,
            'std': input_std
        })
    })
    for p in this_params.parameters():
        p.requires_grad_(False)
    return this_params


def _normalize(x, params, forward=True):
    assert 'scale' in params
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    scale = params['scale']
    offset = params['offset']
    x = x.to(device=scale.device, dtype=scale.dtype)
    src_shape = x.shape
    x = x.reshape(-1, scale.shape[0])
    if forward:
        x = x * scale + offset
    else:
        x = (x - offset) / scale
    x = x.reshape(src_shape)
    return x


class SingleFieldLinearNormalizer(DictOfTensorMixin):

    @torch.no_grad()
    def fit(self, data, last_n_dims=1, dtype=torch.float32, mode='limits',
            output_max=1., output_min=-1., range_eps=1e-4, fit_offset=True):
        self.params_dict = _fit(
            data, last_n_dims=last_n_dims, dtype=dtype, mode=mode,
            output_max=output_max, output_min=output_min,
            range_eps=range_eps, fit_offset=fit_offset)

    @classmethod
    def create_fit(cls, data, **kwargs):
        obj = cls()
        obj.fit(data, **kwargs)
        return obj

    @classmethod
    def create_manual(cls, scale, offset, input_stats_dict):
        def to_tensor(x):
            if not isinstance(x, torch.Tensor):
                x = torch.from_numpy(np.asarray(x))
            x = x.flatten()
            return x

        params_dict = nn.ParameterDict({
            'scale': to_tensor(scale),
            'offset': to_tensor(offset),
            'input_stats': nn.ParameterDict({
                k: to_tensor(v) for k, v in input_stats_dict.items()
            })
        })
        for p in params_dict.parameters():
            p.requires_grad_(False)
        return cls(params_dict)

    @classmethod
    def create_identity(cls, dtype=torch.float32):
        scale = torch.tensor([1], dtype=dtype)
        offset = torch.tensor([0], dtype=dtype)
        input_stats_dict = {
            'min': torch.tensor([-1], dtype=dtype),
            'max': torch.tensor([1], dtype=dtype),
            'mean': torch.tensor([0], dtype=dtype),
            'std': torch.tensor([1], dtype=dtype)
        }
        return cls.create_manual(scale, offset, input_stats_dict)

    def normalize(self, x):
        return _normalize(x, self.params_dict, forward=True)

    def unnormalize(self, x):
        return _normalize(x, self.params_dict, forward=False)

    def __call__(self, x):
        return self.normalize(x)


class LinearNormalizer(DictOfTensorMixin):

    @torch.no_grad()
    def fit(self, data, last_n_dims=1, dtype=torch.float32, mode='limits',
            output_max=1., output_min=-1., range_eps=1e-4, fit_offset=True):
        if isinstance(data, dict):
            for key, value in data.items():
                self.params_dict[key] = _fit(
                    value, last_n_dims=last_n_dims, dtype=dtype, mode=mode,
                    output_max=output_max, output_min=output_min,
                    range_eps=range_eps, fit_offset=fit_offset)
        else:
            self.params_dict['_default'] = _fit(
                data, last_n_dims=last_n_dims, dtype=dtype, mode=mode,
                output_max=output_max, output_min=output_min,
                range_eps=range_eps, fit_offset=fit_offset)

    def __call__(self, x):
        return self.normalize(x)

    def __getitem__(self, key):
        return SingleFieldLinearNormalizer(self.params_dict[key])

    def __setitem__(self, key, value):
        self.params_dict[key] = value.params_dict

    def _normalize_impl(self, x, forward=True):
        if isinstance(x, dict):
            result = dict()
            for key, value in x.items():
                params = self.params_dict[key]
                result[key] = _normalize(value, params, forward=forward)
            return result
        else:
            if '_default' not in self.params_dict:
                raise RuntimeError("Not initialized")
            params = self.params_dict['_default']
            return _normalize(x, params, forward=forward)

    def normalize(self, x):
        return self._normalize_impl(x, forward=True)

    def unnormalize(self, x):
        return self._normalize_impl(x, forward=False)
