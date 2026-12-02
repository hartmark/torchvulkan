# Experimental Flux2 VAE SDPA hook

Opt-in ComfyUI custom node for the measured RX 9060 XT / Flux2 / 1024-square case only.
This is a benchmark integration, not a general VAE memory policy or a default backend change.

Copy this directory into your isolated ComfyUI custom_nodes directory and set
`TVCOMFY_VULKAN_VAE_SDPA_EXPERIMENT=1` before starting ComfyUI with Vulkan.
Install the backend performance stack separately. Do not copy it into a running production installation.

The hook requires PCI 1002:7590, FP16, batch one, a [1,128,64,64] latent,
16x upscaling and the tested Flux2 batch-normalized model signature. Other devices,
shapes and nonempty VAE options use the original decoder. In particular RX7800XT
is excluded: the same attention selected chunked FP32 math there and used more memory.

It calls existing SDPA for the decoder attention. The first successful decode keeps
the original memory estimate; subsequent matching decodes use half that estimate,
with a 2 GiB floor. A tiled fallback does not establish warm state. Attention and
memory-estimate hooks are restored in finally, including on failure. Removing the
node and restarting ComfyUI restores the original behavior.

Historical RX9060XT paired tests found warm VAE 2.084 to 0.712 seconds after the
memory-policy experiment, with identical saved RGB in that series. This does not
establish a portable memory bound. Current sequential full-flow references use
this experiment on Vulkan and normal VAE on ROCm; they are not isolated VAE ABBA.
