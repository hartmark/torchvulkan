// Prototype implementation of Kitchen's regular (not Sylvester) Hadamard.
module kitchen_convrot_probe;
__exported import core.dtype;
import core.indexing;

[[vk::constant_id(0)]] public const uint GROUP_SIZE = 256;
struct PushConstants {
    uint64_t q;
    uint64_t scales;
    uint64_t out;
    uint numel;
    uint width;
    uint scalar_scale;
}
groupshared float values[1024];

[shader("compute")]
[numthreads(256, 1, 1)]
void kitchen_convrot_probe_main<T : ITorchVulkan>(
    uint3 group : SV_GroupID, uint t : SV_GroupIndex, uniform PushConstants pcs)
{
    uint local = t * 4;
    uint index = flat_group(group) * 1024 + local;
    // The final partial workgroup must participate in every barrier.
    float v[4] = {0.0, 0.0, 0.0, 0.0};
    if (index < pcs.numel) {
        uint row = index / pcs.width;
        float scale = float.load(pcs.scales, pcs.scalar_scale != 0 ? 0 : row);
        [ForceUnroll] for (uint k = 0; k < 4; k++) {
            uint64_t address = pcs.q + uint64_t(index) + k;
            uint word = uint.load(address & ~3ull, 0);
            int q = int((word >> (uint(address & 3ull) * 8)) & 255);
            if (q >= 128) q -= 256;
            v[k] = float(q) * scale;
        }
    }
    // The first radix-4 stage stays entirely in registers.
    precise float a = v[0], b = v[1], c = v[2], d = v[3];
    values[local] = ((a + b) + c) - d;
    values[local + 1] = ((a + b) - c) + d;
    values[local + 2] = ((a - b) + c) + d;
    values[local + 3] = ((-a + b) + c) + d;
    GroupMemoryBarrierWithGroupSync();
    uint element = local % GROUP_SIZE;
    for (uint stride = 4; stride < GROUP_SIZE; stride *= 4) {
        uint digit = (element / stride) & 3;
        uint base = local - digit * stride;
        precise float result[4];
        [ForceUnroll] for (uint k = 0; k < 4; k++) {
            precise float av = values[base + k], bv = values[base + k + stride];
            precise float cv = values[base + k + 2 * stride], dv = values[base + k + 3 * stride];
            if (digit == 0) result[k] = ((av + bv) + cv) - dv;
            else if (digit == 1) result[k] = ((av + bv) - cv) + dv;
            else if (digit == 2) result[k] = ((av - bv) + cv) + dv;
            else result[k] = ((-av + bv) + cv) + dv;
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint k = 0; k < 4; k++) values[local + k] = result[k];
        GroupMemoryBarrierWithGroupSync();
    }
    // Adjacent subword outputs belong to one writer, including emulated storage.
    if (index < pcs.numel) {
        T out[4];
        float norm = 1.0 / sqrt(float(GROUP_SIZE));
        [ForceUnroll] for (uint k = 0; k < 4; k++) out[k] = castValue<float, T>(values[local + k] * norm);
        T.storeVec<4>(pcs.out, index, out, 4);
    }
}
