// Experimental external Comfy Kitchen integration, not a proposed ATen API.
// Reuses Kitchen's existing schema; load comfy_kitchen before invoking it.
#include <torch/library.h>
#include "api/ops/helpers.h"

namespace {
at::Tensor convrot_dequant(const at::Tensor& q, const at::Tensor& scale,
                          int64_t group, int64_t code) {
    TORCH_CHECK(q.dim() == 2 && q.scalar_type() == at::kChar,
                "ConvRot probe requires a 2D INT8 weight");
    TORCH_CHECK(group == 4 || group == 16 || group == 64 || group == 256,
                "ConvRot probe supports groups 4,16,64,256");
    TORCH_CHECK(q.size(1) % group == 0, "ConvRot width must be divisible by group");
    TORCH_CHECK(scale.numel() == 1 || scale.numel() == q.size(0),
                "ConvRot requires scalar or one scale per row");
    TORCH_CHECK(code >= 0 && code <= 2, "ConvRot output must be F32/F16/BF16");
    auto dtype = code == 0 ? at::kFloat : code == 1 ? at::kHalf : at::kBFloat16;
    auto device = get_device_context(q);
    TORCH_CHECK(can_dispatch(device, torchvulkan::Kernel::KITCHEN_CONVROT_PROBE, dtype),
                "ConvRot output dtype unavailable on this device");
    auto weights = q.contiguous();
    auto scales = scale.to(q.device(), at::kFloat).reshape({-1}).contiguous();
    auto out = at::empty(q.sizes(), q.options().dtype(dtype));
    TORCH_CHECK(q.numel() <= UINT32_MAX, "ConvRot probe index limit");
    if (!q.numel()) return out;
    SpecializationBuilder spec;
    spec.push(uint32_t(group));
    PushConstantBuilder pcs;
    pcs.push(get_tensor_address(weights)).push(get_tensor_address(scales))
       .push(get_output_address(out)).push(uint32_t(q.numel()))
       .push(uint32_t(q.size(1))).push(uint32_t(scales.numel() == 1));
    device->shader_manager->dispatchShader(
        {torchvulkan::Kernel::KITCHEN_CONVROT_PROBE, dtype}, device->default_subgroup_size,
        spec.build(), pcs.build(), {weights, scales}, {out},
        uint32_t((uint64_t(q.numel()) + 1023) / 1024), 1, 1);
    return out;
}
at::Tensor convrot_dequant_f32(const at::Tensor& q, const at::Tensor& scale, int64_t group) {
    return convrot_dequant(q, scale, group, 0);
}
}

TORCH_LIBRARY_IMPL(comfy_kitchen, PrivateUse1, m) {
    m.impl("dequantize_int8_convrot_weight_dtype", TORCH_FN(convrot_dequant));
    m.impl("dequantize_int8_convrot_weight", TORCH_FN(convrot_dequant_f32));
}
