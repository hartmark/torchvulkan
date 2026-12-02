"""Opt-in, measured Flux2/1024/RX9060XT VAE experiment; not deployed.

Enable with TVCOMFY_VULKAN_VAE_SDPA_EXPERIMENT=1. Warm memory estimate applies
only after a successful decode of the same shape/dtype/device on this VAE.
No new operators: this calls Comfy's existing PyTorch SDPA implementation.
"""
import functools
import json
import logging
import os
import threading
import weakref

import torch
import comfy.sd
import comfy.ops
from comfy.ldm.modules.diffusionmodules import model as dm

_original_decode = comfy.sd.VAE.decode
_warm = weakref.WeakKeyDictionary()
_lock = threading.RLock()


def sdpa(q, k, v):
    # Same layout as dm.pytorch_attention. Let the VAE's normal OOM handler
    # perform the tiled retry so that this experiment can observe that retry.
    shape = q.shape
    batch, channels = shape[:2]
    q, k, v = (t.view(batch, 1, channels, -1).transpose(2, 3).contiguous() for t in (q, k, v))
    out = comfy.ops.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
    return out.transpose(2, 3).reshape(shape)


def eligible(vae, samples, options):
    if os.environ.get('TVCOMFY_VULKAN_VAE_SDPA_EXPERIMENT') != '1':
        return False
    if vae.device.type != 'vulkan' or options:
        return False
    if tuple(samples.shape) != (1, 128, 64, 64) or vae.vae_dtype != torch.float16:
        return False
    if vae.latent_channels != 128 or vae.upscale_ratio != 16:
        return False
    if not hasattr(vae.first_stage_model, 'bn'):
        return False
    import torchvulkan
    props = torchvulkan.get_device_properties(vae.device)
    # RX9060XT tested here. gfx1101 SDPA selected chunked FP32 math and is excluded.
    return props.vendor_id == 0x1002 and props.device_id == 0x7590


@functools.wraps(_original_decode)
def decode(vae, samples, vae_options=None):
    options = {} if vae_options is None else vae_options
    if not eligible(vae, samples, options):
        return _original_decode(vae, samples, options)
    with _lock:
        key = (tuple(samples.shape), vae.vae_dtype, str(vae.device))
        warmed = key in _warm.get(vae, set())
        blocks = [m for m in vae.first_stage_model.decoder.modules() if isinstance(m, dm.AttnBlock)]
        if not blocks:
            return _original_decode(vae, samples, options)
        previous = [(m, m.optimized_attention) for m in blocks]
        estimate = vae.memory_used_decode
        for m, _ in previous:
            m.optimized_attention = sdpa
        if warmed:
            vae.memory_used_decode = lambda shape, dtype: max(estimate(shape, dtype) * 0.5, 2 * 1024**3)
        logging.info('VAE_SDPA_EXPERIMENT %s', json.dumps({'shape':list(samples.shape),'warmed':warmed,'memory_estimate_bytes':vae.memory_used_decode(samples.shape, vae.vae_dtype)}))
        vae._vae_sdpa_tiled_attempt = False
        try:
            result = _original_decode(vae, samples, options)
        finally:
            vae.memory_used_decode = estimate
            for m, original in previous:
                m.optimized_attention = original
        # A tiled OOM fallback must not establish eligibility for a lower estimate.
        # Also avoid retaining a warm marker if a future caller changes model dtype.
        if getattr(vae, '_vae_sdpa_tiled_attempt', False):
            _warm.get(vae, set()).discard(key)
            return result
        _warm.setdefault(vae, set()).add(key)
        return result


@functools.wraps(comfy.sd.VAE.decode_tiled_)
def decode_tiled(vae, *args, **kwargs):
    vae._vae_sdpa_tiled_attempt = True
    return _original_tiled(vae, *args, **kwargs)


_original_tiled = comfy.sd.VAE.decode_tiled_
comfy.sd.VAE.decode_tiled_ = decode_tiled
comfy.sd.VAE.decode = decode
NODE_CLASS_MAPPINGS = {}
