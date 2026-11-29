# ViTPose / NuWa comparison

Status: complete

Device: cuda:0

| Model | AP | Delta AP (points) | Params (M) | Checkpoint (MiB) | GMACs | MAC reduction (%) | Median (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 85.06 | 0.00 | 89.99 | 343.35 | 18.52 | 0.00 | 13.87 | 1.00x |
| skp_anchor | 87.02 | 1.96 | 78.09 | 297.94 | 16.24 | 12.33 | 12.52 | 1.11x |
| activation_global | 83.72 | -1.34 | 52.51 | 200.37 | 11.11 | 40.05 | 10.98 | 1.26x |
| activation_sequential | 84.75 | -0.31 | 52.51 | 200.37 | 11.11 | 40.05 | 10.92 | 1.27x |
| taylor_global | 84.46 | -0.60 | 52.51 | 200.37 | 11.11 | 40.05 | 11.25 | 1.23x |
| taylor_sequential | 84.46 | -0.60 | 52.51 | 200.37 | 11.11 | 40.05 | 10.82 | 1.28x |

AP uses the same species/split and the original AP-10K evaluator.
Latency is batch-1 heatmap forward on cuda:0: fixed CPU threads, warmup, no flip testing,
and no data loading, preprocessing or keypoint decoding. AP keeps config flip testing.
GMACs count matrix operations; matrix GFLOPs in CSV/JSON use two FLOPs per MAC.
Checkpoint size uses the exported model weights/metadata and excludes optimizer state.
CUDA timings synchronize the selected device around each measured forward.
A speedup below 1x means the pruned model was slower on the selected device.
