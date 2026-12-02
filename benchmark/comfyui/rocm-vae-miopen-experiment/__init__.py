"""Opt-in, measured RX 9060 XT / Flux2 / FP16 / 1024-square experiment."""
import functools
import logging
import os
import threading
import weakref

import torch
import comfy.sd
from comfy.ldm.modules.diffusionmodules import model as dm

_original_decode = comfy.sd.VAE.decode
_original_tiled = comfy.sd.VAE.decode_tiled_
_lock = threading.RLock()
_warm = weakref.WeakKeyDictionary()
_active = weakref.WeakKeyDictionary()


def eligible(vae, samples, options):
    if os.environ.get('TVCOMFY_ROCM_VAE_MIOPEN_EXPERIMENT') != '1':
        return False
    if not torch.version.hip or vae.device.type != 'cuda' or options:
        return False
    if tuple(samples.shape) != (1, 128, 64, 64) or vae.vae_dtype != torch.float16:
        return False
    model = vae.first_stage_model
    if vae.latent_channels != 128 or vae.upscale_ratio != 16 or not hasattr(model, 'bn'):
        return False
    if tuple(model.decoder.conv_in.weight.shape) != (512, 32, 3, 3):
        return False
    if tuple(model.decoder.conv_out.weight.shape) != (3, 128, 3, 3):
        return False
    fused_norm = getattr(dm, 'fused_norm_served', None)
    if fused_norm is None or not fused_norm(vae.device, vae.vae_dtype):
        return False
    props = torch.cuda.get_device_properties(vae.device)
    return getattr(props, 'gcnArchName', '').split(':')[0] == 'gfx1200'


@functools.wraps(_original_decode)
def decode(vae, samples, vae_options=None):
    options = {} if vae_options is None else vae_options
    if not eligible(vae, samples, options):
        return _original_decode(vae, samples, options)
    with _lock:
        signature = (tuple(samples.shape), vae.vae_dtype, str(vae.device))
        previous = _warm.get(vae)
        warmed = (previous is not None and previous[0]() is vae.first_stage_model
                  and previous[1] == signature)
        estimate = vae.memory_used_decode
        enabled, benchmark = torch.backends.cudnn.enabled, torch.backends.cudnn.benchmark
        state = {'tiled': False}
        _active[vae] = state
        success = False
        try:
            if warmed:
                vae.memory_used_decode = lambda shape, dtype: max(estimate(shape, dtype) * .8, 768 * 1024**2)
            torch.backends.cudnn.enabled = True
            torch.backends.cudnn.benchmark = False
            logging.info('ROCM_VAE_MIOPEN_EXPERIMENT warmed=%s estimate_bytes=%s',
                         warmed, vae.memory_used_decode(samples.shape, vae.vae_dtype))
            result = _original_decode(vae, samples, options)
            success = bool(torch.isfinite(result).all())
        finally:
            vae.memory_used_decode = estimate
            torch.backends.cudnn.enabled = enabled
            torch.backends.cudnn.benchmark = benchmark
            _active.pop(vae, None)
            if not success or state['tiled']:
                _warm.pop(vae, None)
        if success and not state['tiled']:
            _warm[vae] = (weakref.ref(vae.first_stage_model), signature)
        return result


@functools.wraps(_original_tiled)
def decode_tiled(vae, *args, **kwargs):
    _warm.pop(vae, None)
    state = _active.get(vae)
    if state is not None:
        state['tiled'] = True
    return _original_tiled(vae, *args, **kwargs)


comfy.sd.VAE.decode = decode
comfy.sd.VAE.decode_tiled_ = decode_tiled
NODE_CLASS_MAPPINGS = {}
