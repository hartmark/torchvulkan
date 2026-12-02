# Experimental ROCm Flux2 VAE hook

Opt-in ComfyUI custom node for the measured RX 9060 XT / Flux2 / FP16 / 1024-square case.
Copy this directory into an isolated ComfyUI `custom_nodes` directory and set
`TVCOMFY_ROCM_VAE_MIOPEN_EXPERIMENT=1` before starting ComfyUI with ROCm.
Installing a torchvulkan wheel does not install or activate this node.

The hook enables MIOpen only inside eligible VAE decodes, with algorithm benchmarking
disabled. The first successful decode keeps ComfyUI's original estimate. Matching warm
decodes use 80% of that estimate, with a 768 MiB floor. Original flags and the estimate
restore even on failure. Tiled fallback, nonfinite output, failure, a replaced model or
a changed signature prevents reuse of a warm marker. The returned original result is
preserved, including a tiled result. The lock serializes eligible calls made through
this hook; it cannot protect unrelated code that changes process-wide cuDNN flags.

Eligibility requires ROCm, gfx1200, batch one, `[1,128,64,64]`, FP16, 16x upscaling,
the tested Flux2 BN/decoder channel signature and native fused normalization. Other
hardware, shapes, dtypes and nonempty VAE options bypass the experiment. RX 7800 XT
is deliberately excluded until separately validated. Remove the node and restart
to restore the original implementation.

Original RX 9060 XT ABBA: four independent processes, four full images/process, first
two excluded in each. Four measured values/arm: baseline 9.3608/9.4654/9.5034/9.6595 s;
candidate 8.8919/9.0361/9.0059/8.9610 s. Median 9.4844 -> 8.98345 s (-5.28%).
VAE phase .8983 -> .4223 s. Logs show 613.54 MB weights offloaded per baseline VAE,
zero for the candidate. All sixteen latents were bitidentical; RGB differed by at most
one 8-bit level/component, PSNR 64.53 dB. The sampler did not improve.

One prompt/seed/resolution/device on a shared host, TE executed every image, no
FaceFusion in that original comparison. Torch 2.16.0a0+rocm10.3.0a20261113,
Python 3.12, Kitchen HIP, Flux2 VAE. First MIOpen decode took 8-14 s in observed
runs; these are warm-throughput results. Isolated active PyTorch peak .89 GB is not a
portable or complete driver-memory budget. This is not a generic AMD memory policy.
Broader integration and pressure results must be reported separately.
