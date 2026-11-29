# ViTPose / NuWa comparison

Status: complete

Device: cuda:0

| Model | AP | Delta AP (points) | Params (M) | Checkpoint (MiB) | GMACs | MAC reduction (%) | Median (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 80.36 | 0.00 | 89.99 | 343.35 | 18.52 | 0.00 | 16.27 | 1.00x |
| skp_anchor | 79.81 | -0.55 | 89.63 | 341.95 | 18.45 | 0.38 | 16.39 | 0.99x |
| activation_global | 65.30 | -15.06 | 52.51 | 200.37 | 11.11 | 40.05 | 12.95 | 1.26x |
| activation_sequential | 65.93 | -14.43 | 52.51 | 200.37 | 11.11 | 40.05 | 12.94 | 1.26x |
| taylor_global | 75.15 | -5.21 | 52.51 | 200.37 | 11.11 | 40.05 | 15.80 | 1.03x |
| taylor_sequential | 75.00 | -5.36 | 52.51 | 200.37 | 11.11 | 40.05 | 12.93 | 1.26x |

AP uses the same species/split and the original AP-10K evaluator.
Latency is batch-1 heatmap forward on cuda:0: fixed CPU threads, warmup, no flip testing,
and no data loading, preprocessing or keypoint decoding. AP keeps config flip testing.
GMACs count matrix operations; matrix GFLOPs in CSV/JSON use two FLOPs per MAC.
Checkpoint size uses the exported model weights/metadata and excludes optimizer state.
CUDA timings synchronize the selected device around each measured forward.
A speedup below 1x means the pruned model was slower on the selected device.
