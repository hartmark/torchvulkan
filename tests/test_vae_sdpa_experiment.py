"""CPU-only control-flow tests of the opt-in benchmark hook, with isolated Comfy stubs."""
import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch


@pytest.fixture
def hook(monkeypatch):
    modules = {}
    for name in ['comfy', 'comfy.sd', 'comfy.ops', 'comfy.ldm', 'comfy.ldm.modules',
                 'comfy.ldm.modules.diffusionmodules', 'comfy.ldm.modules.diffusionmodules.model']:
        modules[name] = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(modules[parent], child, modules[name])
    class Block:
        optimized_attention = 'original'
    class VAE:
        fail = False
        tiled = False
        def __init__(self):
            self.device = types.SimpleNamespace(type='vulkan')
            self.vae_dtype = torch.float16
            self.latent_channels = 128
            self.upscale_ratio = 16
            self.block = Block()
            self.first_stage_model = types.SimpleNamespace(bn=True, decoder=types.SimpleNamespace(modules=lambda: [self.block]))
            self.memory_used_decode = lambda shape, dtype: 6 * 1024**3
            self.observed = []
        def decode(self, samples, options):
            self.observed.append((self.memory_used_decode(samples.shape, self.vae_dtype), self.block.optimized_attention))
            if self.fail:
                raise RuntimeError('injected decode failure')
            if self.tiled:
                return self.decode_tiled_(samples)
            return samples
        def decode_tiled_(self, samples):
            return samples
    modules['comfy.sd'].VAE = VAE
    modules['comfy.ldm.modules.diffusionmodules.model'].AttnBlock = Block
    tv = types.ModuleType('torchvulkan')
    tv.get_device_properties = lambda device: types.SimpleNamespace(vendor_id=0x1002, device_id=0x7590)
    monkeypatch.setitem(sys.modules, 'torchvulkan', tv)
    monkeypatch.setenv('TVCOMFY_VULKAN_VAE_SDPA_EXPERIMENT', '1')
    path = Path(__file__).parents[1] / 'benchmark/comfyui/vae-sdpa-experiment/__init__.py'
    spec = importlib.util.spec_from_file_location('vae_sdpa_experiment_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, VAE(), torch.empty(1, 128, 64, 64, dtype=torch.float16), tv


def test_first_decode_conservative_then_warm_and_restore(hook):
    module, vae, samples, _ = hook
    estimate = vae.memory_used_decode
    assert vae.decode(samples) is samples
    assert vae.decode(samples) is samples
    assert [row[0] for row in vae.observed] == [6 * 1024**3, 3 * 1024**3]
    assert all(row[1] is module.sdpa for row in vae.observed)
    assert vae.block.optimized_attention == 'original'
    assert vae.memory_used_decode is estimate


def test_exception_restores_hooks_and_does_not_warm(hook):
    module, vae, samples, _ = hook
    estimate = vae.memory_used_decode
    vae.fail = True
    with pytest.raises(RuntimeError, match='injected'):
        vae.decode(samples)
    assert vae.block.optimized_attention == 'original'
    assert vae.memory_used_decode is estimate
    vae.fail = False
    vae.decode(samples)
    assert vae.observed[-1][0] == 6 * 1024**3


def test_tiled_fallback_discards_warm_state(hook):
    module, vae, samples, _ = hook
    vae.decode(samples)
    vae.tiled = True
    vae.decode(samples)
    vae.tiled = False
    vae.decode(samples)
    assert [row[0] for row in vae.observed] == [6 * 1024**3, 3 * 1024**3, 6 * 1024**3]


@pytest.mark.parametrize('excluded', ['disabled', 'device', 'shape', 'dtype', 'options'])
def test_excluded_cases_use_original_decode(hook, monkeypatch, excluded):
    module, vae, samples, tv = hook
    options = {}
    if excluded == 'disabled': monkeypatch.delenv('TVCOMFY_VULKAN_VAE_SDPA_EXPERIMENT')
    if excluded == 'device': tv.get_device_properties = lambda device: types.SimpleNamespace(vendor_id=0x1002, device_id=0x747e)
    if excluded == 'shape': samples = samples[:, :, :32]
    if excluded == 'dtype': vae.vae_dtype = torch.bfloat16
    if excluded == 'options': options = {'tile_x': 64}
    vae.decode(samples, options)
    assert vae.observed[-1][1] == 'original'
    assert vae not in module._warm
