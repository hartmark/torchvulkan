"""CPU lifecycle checks of the opt-in benchmark hook with isolated Comfy stubs."""
import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch


@pytest.fixture
def hook(monkeypatch):
    modules = {}
    for name in ['comfy', 'comfy.sd', 'comfy.ldm', 'comfy.ldm.modules',
                 'comfy.ldm.modules.diffusionmodules', 'comfy.ldm.modules.diffusionmodules.model']:
        modules[name] = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(modules[parent], child, modules[name])
    class Model:
        def __init__(self):
            self.bn = object()
            self.decoder = types.SimpleNamespace(
                conv_in=types.SimpleNamespace(weight=torch.empty(512, 32, 3, 3)),
                conv_out=types.SimpleNamespace(weight=torch.empty(3, 128, 3, 3)))
    class VAE:
        fail = False
        tiled = False
        nonfinite = False
        def __init__(self):
            self.device = types.SimpleNamespace(type='cuda')
            self.vae_dtype = torch.float16
            self.latent_channels = 128
            self.upscale_ratio = 16
            self.first_stage_model = Model()
            self.memory_used_decode = lambda shape, dtype: 3 * 1024**3
            self.observed = []
        def decode(self, samples, options):
            self.observed.append((self.memory_used_decode(samples.shape, self.vae_dtype),
                                  torch.backends.cudnn.enabled, torch.backends.cudnn.benchmark))
            if self.fail: raise RuntimeError('injected decode failure')
            if self.tiled: return self.decode_tiled_(samples)
            if self.nonfinite: return torch.full_like(samples, float('nan'))
            return samples
        def decode_tiled_(self, samples):
            return samples
    modules['comfy.sd'].VAE = VAE
    dm = modules['comfy.ldm.modules.diffusionmodules.model']
    dm.fused_norm_served = lambda device, dtype: True
    monkeypatch.setattr(torch.version, 'hip', '7.18')
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda device: types.SimpleNamespace(gcnArchName='gfx1200:xnack-'))
    monkeypatch.setattr(torch.backends.cudnn, 'enabled', False)
    monkeypatch.setattr(torch.backends.cudnn, 'benchmark', True)
    monkeypatch.setenv('TVCOMFY_ROCM_VAE_MIOPEN_EXPERIMENT', '1')
    path = Path(__file__).parents[1] / 'benchmark/comfyui/rocm-vae-miopen-experiment/__init__.py'
    spec = importlib.util.spec_from_file_location('rocm_vae_hook_test', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module, VAE(), torch.zeros(1, 128, 64, 64, dtype=torch.float16), dm


def test_first_decode_then_warm_and_restore(hook):
    module, vae, samples, _ = hook
    estimate = vae.memory_used_decode
    assert vae.decode(samples) is samples
    assert vae.decode(samples) is samples
    assert [r[0] for r in vae.observed] == [3 * 1024**3, 3 * 1024**3 * .8]
    assert all(r[1:] == (True, False) for r in vae.observed)
    assert vae.memory_used_decode is estimate
    assert not torch.backends.cudnn.enabled and torch.backends.cudnn.benchmark
    assert vae not in module._active


@pytest.mark.parametrize('failure', ['exception', 'tiled', 'nonfinite'])
def test_failed_or_tiled_decode_discards_warm_state(hook, failure):
    module, vae, samples, _ = hook
    vae.decode(samples)
    estimate = vae.memory_used_decode
    if failure == 'exception':
        vae.fail = True
        with pytest.raises(RuntimeError, match='injected'): vae.decode(samples)
        vae.fail = False
    elif failure == 'tiled':
        vae.tiled = True
        assert vae.decode(samples) is samples
        vae.tiled = False
    else:
        vae.nonfinite = True
        assert torch.isnan(vae.decode(samples)).all()
        vae.nonfinite = False
    assert vae not in module._warm and vae not in module._active
    assert vae.memory_used_decode is estimate
    assert not torch.backends.cudnn.enabled and torch.backends.cudnn.benchmark
    vae.decode(samples)
    assert vae.observed[-1][0] == 3 * 1024**3


def test_replaced_model_requires_conservative_decode(hook):
    module, vae, samples, _ = hook
    vae.decode(samples)
    vae.first_stage_model = type(vae.first_stage_model)()
    vae.decode(samples)
    assert vae.observed[-1][0] == 3 * 1024**3


def test_floor(hook):
    _, vae, samples, _ = hook
    vae.memory_used_decode = lambda shape, dtype: 900 * 1024**2
    vae.decode(samples); vae.decode(samples)
    assert vae.observed[-1][0] == 768 * 1024**2


@pytest.mark.parametrize('excluded', ['disabled', 'nvidia', 'cpu', 'gfx1101', 'shape', 'dtype', 'options', 'model', 'unfused'])
def test_unsupported_cases_bypass(hook, monkeypatch, excluded):
    module, vae, samples, dm = hook
    options = {}
    if excluded == 'disabled': monkeypatch.delenv('TVCOMFY_ROCM_VAE_MIOPEN_EXPERIMENT')
    if excluded == 'nvidia': monkeypatch.setattr(torch.version, 'hip', None)
    if excluded == 'cpu': vae.device.type = 'cpu'
    if excluded == 'gfx1101': monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda device: types.SimpleNamespace(gcnArchName='gfx1101'))
    if excluded == 'shape': samples = samples[:, :, :32]
    if excluded == 'dtype': vae.vae_dtype = torch.bfloat16
    if excluded == 'options': options = {'tile_x': 64}
    if excluded == 'model': vae.first_stage_model.decoder.conv_in.weight = torch.empty(256, 32, 3, 3)
    if excluded == 'unfused': dm.fused_norm_served = lambda device, dtype: False
    assert vae.decode(samples, options) is samples
    assert vae.observed[-1][1:] == (False, True)
    assert vae not in module._warm
