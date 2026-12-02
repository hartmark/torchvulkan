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
Broader follow-up: four motifs x two seeds at 1024-square, eight paired samples/arm
after one initial warmup/arm, gave graph medians 9.41415 -> 8.7888 s and VAE
.62660 -> .42084 s. All paired latents were exact; RGB differed by at most two
8-bit levels (PSNR 62.95-65.15 dB). Three paired bypass cases (512-square,
768-square and 1024x768) produced exact RGB and latents. This is a separate
alternating-pair series, not additional independent ABBA confirmation samples.

Synthetic pressure held 1 or 2 GiB of extra committed GPU tensors throughout each
six-graph process (two warmups, two measured samples/arm). All jobs completed with
finite output and no logged OOM or tiled fallback. With 2 GiB, candidate jobs were
41.7743 and 15.6598 s versus baseline 17.4932 and 15.4678 s. The large slowdown is
retained, not excluded: this policy does not guarantee faster execution under
memory pressure. Whole-graph peak allocation was about 16.06 GB there; the isolated
VAE peak does not describe that workload. Pressure tests are small and synthetic,
not evidence of a universal safe memory budget or production readiness.

On RX 7800 XT / gfx1101 the packaged hook correctly bypassed both tested shapes.
A separate manually enabled MIOpen 512-square VAE comparison gave warm medians
.09120 -> .08822 s and active PyTorch peak 766.47 -> 479.50 MB. First MIOpen decode
was 2.64 s versus baseline .38 s. This component-only result does not validate the
reduced estimate on that GPU; it remains excluded. No 1024-square decode was run
on the desktop. Fifteen lifecycle tests passed on each host.

The attempted full current-Ping FaceFusion series did not yield a usable paired
throughput comparison on the shared host. After fixing the isolated container's
missing ROCm library paths, one complete baseline image swapped a detected face
with the actual ROCm provider, but took 314.66 s (257.61 s in FaceFusion). Even
with pinned memory disabled as in production, the following text-encoder reload
stalled with over 11 GB of the parent process in swap. The bounded experiment was
stopped and production restored. This cold image is retained, not counted as a
warm sample or a candidate speedup. Full-flow FaceFusion performance remains
unvalidated under adequate host-memory conditions; decoder-only quality and
the generation-only timings above do not establish that result.

A separate six-job VAE -> current FaceFusion integration used frozen portrait
and hand-near-face latents, with no textencoder/sampler models resident. All six
jobs swapped one detected face on real ROCm sessions with finite changed output.
Two paired measured fixtures have exact latents and pre-swap RGB max 1/255;
post-swap RGB max 3/255 (portrait) and 7/255 (hand), PSNR 62.13 and 60.54 dB.
Small decoder changes can propagate through detection, landmarks and the swap;
the complete output is not bitidentical. Warm component graph medians 8.248 ->
7.984 s (n=2/arm, overlapping timings) are not whole-flow throughput or a robust
FaceFusion speedup. FaceFusion settings: engine 3.9.2, HyperSwap 1c, 1024 pixel
boost, XSeg3 occlusion, selector many; no enhancer/expression restore. The existing
content guard remains enabled in the worker.
