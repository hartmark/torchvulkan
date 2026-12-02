"""Numerical/storage contract of the experimental existing-Kitchen-op backend."""
import math
import pytest
import torch
import torchvulkan

try:
    import comfy_kitchen  # Registers Kitchen's real schemas when installed.
except ModuleNotFoundError as error:
    if error.name != 'comfy_kitchen':
        raise
    # CI does not depend on Kitchen. Declare only its two existing schemas,
    # retaining the library for the lifetime of the test process.
    _schemas = torch.library.Library('comfy_kitchen', 'FRAGMENT')
    _schemas.define('dequantize_int8_convrot_weight_dtype(Tensor q, Tensor scale, int group_size, int output_dtype_code) -> Tensor')
    _schemas.define('dequantize_int8_convrot_weight(Tensor q, Tensor scale, int group_size) -> Tensor')

op = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype

def reference(q, scale, group):
    h4 = torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]], dtype=torch.float64)
    h = h4
    while h.shape[0] < group:
        h = torch.kron(h, h4)
    products = (q.float() * scale.float()).double().reshape(-1, group)
    result = (products @ (h / math.sqrt(group))).reshape(q.shape)
    stages = (group.bit_length()-1)//2
    bound = (3*stages+1) * torch.finfo(torch.float32).eps * products.abs().sum(-1,keepdim=True) / math.sqrt(group)
    return result, bound.expand(-1,group).reshape(q.shape)

@pytest.mark.parametrize('group',[4,16,64,256])
@pytest.mark.parametrize('code,dtype',[(0,torch.float32),(1,torch.float16),(2,torch.bfloat16)])
@pytest.mark.parametrize('scales',['dyadic','row','scalar'])
@pytest.mark.parametrize('layout',['dense','transpose','offset_slice'])
def test_convrot_reference(group,code,dtype,scales,layout):
    generator = torch.Generator().manual_seed(731)
    shape = (5,3*group)
    q = torch.randint(-128,128,shape,dtype=torch.int8,generator=generator)
    if layout == 'transpose':
        q = q.T.contiguous().T
    elif layout == 'offset_slice':
        storage = torch.empty(shape[0],shape[1]*2+1,dtype=torch.int8)
        storage[:,1::2] = q
        q = storage[:,1::2]
    scale = torch.full((5,1),1/128) if scales=='dyadic' else torch.rand((1,1) if scales=='scalar' else (5,1),generator=generator)*.02+.0001
    expected,bound = reference(q,scale,group)
    result = op(q.to('vulkan'),scale.to('vulkan'),group,code)
    assert result.dtype == dtype and result.shape == q.shape
    actual = result.cpu()
    if scales == 'dyadic':
        torch.testing.assert_close(actual,expected.to(dtype),rtol=0,atol=0)
    else:
        info = torch.finfo(dtype)
        total_bound = bound + info.eps/2*expected.abs() + info.tiny*info.eps/2
        assert bool(((actual.double()-expected).abs() <= total_bound).all())

@pytest.mark.parametrize('shape',[(0,256),(3,0)])
@pytest.mark.parametrize('code,dtype',[(0,torch.float32),(1,torch.float16),(2,torch.bfloat16)])
def test_convrot_empty(shape,code,dtype):
    result=op(torch.empty(shape,dtype=torch.int8,device='vulkan'),torch.ones(1,device='vulkan'),256,code)
    assert result.shape==shape and result.dtype==dtype

@pytest.mark.parametrize('group',[16,64,256])
def test_convrot_f32_entry_and_cpu_scale(group):
    q=torch.ones((3,3*group),dtype=torch.int8,device='vulkan')
    scale=torch.ones(1)
    expected=torch.ones((3,3*group))
    torch.testing.assert_close(op(q,scale,group,0).cpu(),expected,rtol=0,atol=0)
    torch.testing.assert_close(torch.ops.comfy_kitchen.dequantize_int8_convrot_weight(q,scale,group).cpu(),expected,rtol=0,atol=0)

@pytest.mark.parametrize('group,shape,scales,code',[(8,(2,256),2,1),(256,(2,255),2,1),(256,(2,256),3,1),(256,(2,256),2,5)])
def test_convrot_rejects_unsupported_inputs(group,shape,scales,code):
    with pytest.raises(RuntimeError):
        op(torch.zeros(shape,dtype=torch.int8,device='vulkan'),torch.ones(scales,device='vulkan'),group,code)

@pytest.mark.parametrize('code,bytes_per_element',[(0,4),(1,2)])
def test_convrot_has_no_full_size_intermediate(code,bytes_per_element):
    q=torch.ones((1024,4096),dtype=torch.int8,device='vulkan')
    scale=torch.ones((1024,1),device='vulkan')
    torchvulkan.synchronize()
    baseline=torchvulkan.memory_allocated()
    torchvulkan.reset_peak_memory_stats()
    result=op(q,scale,256,code)
    torchvulkan.synchronize()
    extra=torchvulkan.max_memory_allocated()-baseline
    assert extra < q.numel()*bytes_per_element + 2*1024**2
    torch.testing.assert_close(result[:1].cpu().float(),torch.ones((1,4096)),rtol=0,atol=0)
