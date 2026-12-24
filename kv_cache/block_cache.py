"""Experimental append-only BF16/INT8/INT4 cache using HQQ integer packing."""
import torch
from transformers.cache_utils import Cache, HQQQuantizedLayer


class BlockwiseHQQ(HQQQuantizedLayer):
    """Quantize completed blocks once and keep a short live BF16 suffix.

    The current FlashAttention-2 integration still receives dense K/V on each
    attention call. It never re-encodes a block already in the cache.
    """

    def __init__(self, bits, residual_length):
        super().__init__(
            nbits=bits, axis_key=1, axis_value=1, q_group_size=64,
            residual_length=residual_length,
        )
        self._quantized_keys = []
        self._quantized_values = []

    def _pack(self, states, axis):
        quantized, metadata = self.quantizer.quantize(
            states.contiguous(), nbits=self.nbits, axis=axis, group_size=self.q_group_size,
            compute_dtype=states.dtype, device=states.device, optimize=False,
        )
        self.quantizer.cuda(quantized, meta=metadata, device=states.device)
        metadata["compute_dtype"] = states.dtype
        return quantized, metadata

    def update(self, key_states, value_states, *args, **kwargs):
        del args, kwargs
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.cumulative_length += key_states.shape[-2]
        keys = torch.cat((self.keys, key_states), dim=-2) if self.keys.numel() else key_states
        values = torch.cat((self.values, value_states), dim=-2) if self.values.numel() else value_states
        dense_keys = self._assemble(self._quantized_keys, keys)
        dense_values = self._assemble(self._quantized_values, values)
        if keys.shape[-2] >= 2 * self.residual_length:
            split = keys.shape[-2] - self.residual_length
            self._quantized_keys.append(self._pack(keys[..., :split, :], self.axis_key))
            self._quantized_values.append(self._pack(values[..., :split, :], self.axis_value))
            # Clone so the small suffix does not keep the full BF16 block alive.
            self.keys = keys[..., split:, :].clone()
            self.values = values[..., split:, :].clone()
        else:
            self.keys, self.values = keys, values
        return dense_keys, dense_values

    def _assemble(self, encoded, current):
        if not encoded:
            return current
        prefix = [self._dequantize(block).to(dtype=current.dtype) for block in encoded]
        return torch.cat([*prefix, current], dim=-2)


def blockwise_cache(config, bits, residual_length):
    layers = [
        BlockwiseHQQ(bits, residual_length)
        for _ in range(config.get_text_config().num_hidden_layers)
    ]
    return Cache(layers=layers)
