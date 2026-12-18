# Using this project

This project prunes a ViTPose model for one or more animal species. The
experiments below create **one cat-and-dog model and one separate horse model**.

## Get ready

Follow [SETUP.md](SETUP.md) to install the dependencies and arrange the data
and pretrained checkpoint. Activate your environment, then open a terminal
in the project root—the folder containing `main.py`.

The default locations are:

```text
checkpoints/split_base/ap10k.pth  pretrained ViTPose-B model
data/ap-10k/                     dataset and annotations
outputs/                        generated models, logs and results
```

Check that the model loads:

```console
python main.py check-model
```

GPU is used automatically when available; otherwise the code uses CPU.
Add `--device cpu` to a model command to force CPU execution.

## Choose your species

List the available species, then prepare your selection:

```console
python main.py prepare --list
python main.py prepare --species cat dog
python main.py prepare --species horse
```

Use `--species dog` for one species, or `--species all` for every species.
Quote names containing spaces, for example `--species cat "brown bear"`.
Preparation creates filtered annotations and reuses the original images.
It also saves a config with the dataset paths already filled in under
`outputs/nuwa_prepare/<species>/split1/config.py`. Continue with the commands
below; no Python code needs to be copied or edited.

## Try a quick run

```console
python main.py derive --species cat dog --pruning-rate 0.1 --mask-lr 1e-4 --beta-lr 1e-2 --learning-rate 1e-5 --lr-scheduler cosine --smoke-test --out-dir outputs/cat_dog_base_alpha01_lr10_smoke
```

This checks the pipeline with ten mask updates and two calibration crops.
It skips accuracy evaluation. Use it to confirm everything runs before
starting a full experiment.

## Run the full pipeline

Use these explicit learning-rate overrides for the 10x-reduced experiments.
The stored defaults use the original learning rates shown in the table.

| Learning rate | Original | These experiments (10x lower) |
| --- | ---: | ---: |
| Mask | `1e-3` | `1e-4` |
| Beta | `0.1` | `0.01` |
| Fine-tuning, when enabled | `1e-4` | `1e-5` |

Cats and dogs together:

```console
python main.py derive --species cat dog --device cuda:0 --pruning-rate 0.1 --mask-lr 1e-4 --beta-lr 1e-2 --learning-rate 1e-5 --lr-scheduler cosine --out-dir outputs/cat_dog_base_alpha01_lr10
```

Horses:

```console
python main.py derive --species horse --device cuda:0 --pruning-rate 0.1 --mask-lr 1e-4 --beta-lr 1e-2 --learning-rate 1e-5 --lr-scheduler cosine --out-dir outputs/horse_base_alpha01_lr10
```

Each run learns masks, prunes the Base model, and compares the original and
generated models. Both use split 1, seed 42, batch size 1, 10,000 mask updates,
128 calibration crops, and validation every 1,000 updates. Alpha `0.1` targets
a 10% reduction in matrix computation (MACs); the report shows the achieved
reduction and measured performance.

Cosine scheduling uses 100 warmup updates and decays each rate to 10% of its
peak by the end of its training stage. Final rates are `1e-5` for masks,
`1e-3` for beta controls, and `1e-6` for optional fine-tuning.

Use a **new output folder for each fresh run**. To fine-tune the weights after
pruning, add `--retrain --finetune-steps 1000` to the command.

## Find and evaluate your model

Results are saved separately in `outputs/cat_dog_base_alpha01_lr10/` and
`outputs/horse_base_alpha01_lr10/`. Both folders use this layout:

| File | What it contains |
| --- | --- |
| `anchor/anchor.pth` | Model produced by mask learning |
| `ofp/edge.pth` | Final pruned model |
| `comparison/comparison.md` | Accuracy, model size, computation and timing comparison |
| `finetune/best.pth` | Best fine-tuned model, when `--retrain` is enabled |

Evaluate the pruned model on the selected species' validation data:

```console
python main.py evaluate --checkpoint outputs/cat_dog_base_alpha01_lr10/ofp/edge.pth
```

```console
python main.py evaluate --checkpoint outputs/horse_base_alpha01_lr10/ofp/edge.pth
```

The species list is read from the checkpoint, so you do not need to repeat
`--species`. Evaluation prints AP and saves predictions and metrics under
`outputs/nuwa_eval/`.

## Choose a pruning method (Vanilla, Taylor, A3)

Toggle the neuron-ranking method with `--ranking` on either `derive` or `prune`:

| Method | Option | How it ranks neurons | Needs labels? |
| --- | --- | --- | --- |
| Vanilla NuWa | `--ranking nuwa` *(default)* | Average activation magnitude | No |
| Taylor | `--ranking taylor` | Pose-loss sensitivity (gate gradients) | Yes |
| A3 (OBS) | `--ranking obs` | Refit error after FC2 compensation | No |

### Prune from an existing anchor (recommended)

```console
python main.py prune --anchor outputs/horse_base/anchor/anchor.pth --pruning-rate 0.4 --ranking nuwa   --out-dir outputs/horse_vanilla
python main.py prune --anchor outputs/horse_base/anchor/anchor.pth --pruning-rate 0.4 --ranking taylor --out-dir outputs/horse_taylor
python main.py prune --anchor outputs/horse_base/anchor/anchor.pth --pruning-rate 0.4 --ranking obs    --out-dir outputs/horse_a3
```

### Prune directly from the pretrained model (no mask learning)

```console
python main.py prune --base-checkpoint checkpoints/split_base/ap10k.pth --species dog --pruning-rate 0.4 --ranking taylor --out-dir outputs/dog_taylor
```

### Full pipeline (`derive`) with a chosen method

```console
python main.py derive --species horse --pruning-rate 0.4 --ranking taylor --out-dir outputs/horse_derive_taylor
```

- Each `prune` run saves its model to `<out-dir>/edge.pth`; evaluate it with
  `python main.py evaluate --checkpoint <out-dir>/edge.pth`.
- Add `--blend-with obs` (e.g., with `--ranking taylor`) to blend two rankings.
- To run all three methods back-to-back on identical crops, use
  `python -m nuwa.experiments.run_ranking_matrix --help`.

## Run a model on photos and videos

`predict-image` and `predict-video` work with **any** checkpoint in this
project: the pretrained baseline, an SKP `anchor.pth`, a pruned `edge.pth`,
or a fine-tuned `best.pth`.

### Photos (`predict-image`)

```console
# Single photo
python main.py predict-image --input path/to/horse.jpg --checkpoint outputs/horse_base/ofp/edge.pth --out outputs/vis_horse.jpg

# Folder of photos
python main.py predict-image --input path/to/photos --checkpoint outputs/horse_base/ofp/edge.pth --out-dir outputs/vis_photos

# AP-10K / COCO JSON with ground-truth boxes
python main.py predict-image --json-file data/ap-10k/annotations/species/horse/ap10k-val-split1.json --checkpoint outputs/horse_base/ofp/edge.pth --out-dir outputs/vis_horse_val --max-images 10
```

### Videos (`predict-video`)

```console
python main.py predict-video --input path/to/video.mp4 --checkpoint outputs/horse_base/ofp/edge.pth --out outputs/vis_video.mp4
```

### Common options

By default, photos and videos use the full frame (works offline with no extra
detector weights). Add any of these flags to customize detection or output:

| Option | What it does |
| --- | --- |
| `--detector torchvision --det-class horse` | Auto-detect animals (`animal`, `dog`, `cat`, `horse`, `all`, ...) |
| `--bbox X1 Y1 X2 Y2` | Specify an explicit pixel box (repeat for multiple animals) |
| `--kpt-thr 0.3 --radius 4 --thickness 1` | Adjust keypoint threshold and drawing size |
| `--no-flip-test` | Skip flip augmentation for faster video inference |
| `--stride 2 --max-frames 100` | Video preview: process every 2nd frame, stop at 100 frames |
| `--save-json` | Also save predicted keypoints and boxes as JSON |
| `--show` | Preview results live in a window (press `q` to quit) |

## Get more help

```console
python main.py --help
python main.py derive --help
python main.py prune --help
python main.py predict-image --help
python main.py predict-video --help
```

See [README.md](README.md) for individual stages, checkpoint reuse, profiling
and ablation commands. See [WORKFLOW.md](WORKFLOW.md) for the research plan.
Add `--verbose` to any command when you need detailed diagnostic output.
