# Will It OOM?

Predicting the peak GPU memory of a PyTorch training job from its configuration,
before the job is launched. CS 441 (Fall 2026) final project.

The usual way to check whether a job fits is a back-of-the-envelope formula:
parameters + gradients + optimizer state + activations. On 1,822 jobs we measured
on an NVIDIA A100 40GB, that formula misses the measured peak by more than 10% on
three quarters of the runs and underestimates by more than 10% on 70% of them,
mostly because it cannot see what PyTorch's caching allocator reserves, cuDNN
workspaces, and fragmentation. We train a gradient-boosted model to predict the
formula's error and use it to make the fit / no-fit call.

## Repository layout

```
oomnet/
  config_space.py   the space of training configs and the size-stratified sampler
  models.py         MLP / VGG-style CNN / Transformer LM (training), plus ViT,
                    bottleneck ResNet and depthwise-separable CNN (test only)
  formula.py        the analytic estimate (baseline + feature source) and two
                    alternative formulas (static-only, Korthikanti et al. 2022)
  worker.py         measures ONE config in a fresh process, prints one JSON line
  sweep.py          runs many configs, appends to a JSONL file, resumable
  data.py           loads sweep output into a DataFrame
  features.py       architecture-agnostic features, so unseen architectures work
configs/
  test_set.jsonl    the hand-designed test set (4 slices, 198 configs)
data/
  train_s100..s104.jsonl   training sweep, 1,850 measurements (1,822 unique configs)
  pilot.jsonl              24-config pilot
  test_raw.jsonl           test set measurements
scripts/
  delta_sweep.sbatch, run_test_set.sh, env.sh, pilot.sh   running on NCSA Delta
  make_test_configs.py     builds configs/test_set.jsonl
  baseline_findings.py     how wrong is the formula (motivation)
  formula_baselines.py     the alternative formulas
  final_eval.py            all models, ablations, OOM decision, significance, figures
  will_it_oom.py           demo: predict memory and the largest batch that fits
results/
  final/                   tables (CSV), figures (PNG), summary.json, saved model
```

## Data

Every row is one training configuration that we built and trained for 5 real steps
on an A100-SXM4-40GB on NCSA Delta, each in its own process, recording PyTorch's
peak reserved memory or the out-of-memory error. Inputs are random tensors of the
right shape, since memory depends on shapes, not values. No external dataset is used.

- **Training sweep**: MLPs, VGG-style CNNs and Transformer LMs, 4 precisions,
  4 optimizers, optional gradient checkpointing. Configs are stratified by the
  formula's estimate relative to the card, so many land near the limit.
- **Test set** (`configs/test_set.jsonl`), designed by hand, none of it in training:
  - `extrapolation`: seen architectures with settings beyond the training range
  - `unseen_arch`: ViT, bottleneck ResNet, depthwise-separable CNN
  - `real`: GPT-2 small, a BERT-base-sized encoder, ResNet-50, ViT-B/16
    (parameter counts match the reference implementations exactly)
  - `boundary`: seen architectures placed close to the card's memory limit

## Reproducing the results

```bash
pip install -r requirements.txt
python scripts/baseline_findings.py "data/train_s*.jsonl"   # formula vs measured
python scripts/final_eval.py                                # everything in results/final/
python scripts/will_it_oom.py --model gpt2-small --batch 32 --precision fp32
```

Collecting new measurements needs a CUDA GPU; see `scripts/delta_sweep.sbatch`
and `scripts/run_test_set.sh` for how we ran them on Delta.

## Results (hand-designed test set, 192 usable configs: 125 ran, 67 OOM)

Six test configs could not be labelled and are excluded: two MLPs with ~10B
parameters exceeded the job's 32 GB of host RAM while being built, and four
depthwise CNNs hit PyTorch's 32-bit indexing limit (a tensor over 2^31 elements),
a failure that is not about memory at all.

Share of runs predicted within 10% of the measured peak:

| method | extrapolation | unseen arch | real models | boundary | all |
| --- | --- | --- | --- | --- | --- |
| analytic formula | 18.2 | 45.9 | 50.0 | 45.8 | 42.4 |
| formula x calibrated factor | 45.5 | 27.0 | 19.0 | 41.7 | 30.4 |
| linear regression (log) | 27.3 | 13.5 | 21.4 | 20.8 | 20.0 |
| MLP on formula residual | 40.9 | 27.0 | 69.0 | 83.3 | 54.4 |
| **GBT on formula residual** | **59.1** | 40.5 | 61.9 | **91.7** | **60.8** |

- Mean absolute error: formula 3.83 GiB, GBT 2.68 GiB (paired bootstrap gap 1.14 GiB,
  95% CI [0.20, 2.14]; Wilcoxon p = 0.003). Underestimates by 10% or more: formula
  49.6% of runs, GBT 5.6%.
- OOM call, safety factor tuned on training data for a 99% catch rate: the formula
  needs x1.76 and then blocks 43.2% of runnable test jobs; the GBT catches 98.5% of
  test OOMs while blocking 18.4%.
- Weak spot: unseen architectures. The GBT over-corrects ResNets, whose formula is
  already accurate, so its error there is worse than the formula's, but it errs on
  the safe side (0% underestimates by 10% or more).

Full tables, significance tests, the learning curve and figures are in `results/final/`.
