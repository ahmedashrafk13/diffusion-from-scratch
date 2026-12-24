# CNN Diffusion Model From Scratch + Synthetic Data Engine

[![CI](https://github.com/ahmedashrafk13/diffusion-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmedashrafk13/diffusion-from-scratch/actions/workflows/tests.yml)

A convolutional diffusion model implemented from the equations (U-Net, noise schedules, DDPM and DDIM sampling,
classifier-free guidance), then used to generate synthetic defect data for MVTec AD. The project tests whether
that data actually improves a downstream defect classifier and detector.

**Problem.** Generative models are usually used through a library call. This project implements the generative
process itself, then answers a practical question: *does synthetic data from the model improve performance on a
real industrial task?* The downstream change is the headline result. It is reported as measured, whether it is
positive, negative, or no effect. **Status: built and tested, full training run still to do.**

## What is built

| part | where | notes |
|---|---|---|
| Convolutional U-Net (the CNN core) | [dfs/unet.py](dfs/unet.py) | residual conv blocks with GroupNorm/SiLU, strided-conv down / nearest+conv up paths, skip connections, multi-head **self-attention** and **cross-attention** (queries from the feature map, keys/values from a context sequence), **sinusoidal time-step embedding** → MLP → scale/shift (FiLM) in every ResBlock, zero-initialised residual outputs |
| Diffusion process | [dfs/diffusion.py](dfs/diffusion.py) | closed-form forward process `q(x_t \| x_0)`, the posterior `q(x_{t-1} \| x_t, x_0)`, **linear** (Ho et al.) and **cosine** (Nichol & Dhariwal) β schedules, ε-prediction objective `L_simple` |
| Samplers | [dfs/samplers.py](dfs/samplers.py) | ancestral **DDPM** (1000 steps), **DDIM** on any sub-sequence with η control, **classifier-free guidance** (conditional + null-token passes batched together, guidance scale `w`), RePaint-style known-region replacement for inpainting, slerp for latent interpolation |
| Training | [dfs/trainer.py](dfs/trainer.py) | EMA, warm-up, grad clipping, fp16 autocast where the GPU supports it, label dropout to train the null token, **atomic checkpoint save/resume** (model, EMA, optimizer, scaler, RNG) so runs survive free-GPU disconnects |
| Metrics | [dfs/metrics.py](dfs/metrics.py) | **FID** (Fréchet distance on InceptionV3 pool features), **KID** (unbiased polynomial-kernel MMD²), **CLIP Score** (OpenCLIP ViT-B/32); the math is written out, only network weights are borrowed |
| Defect generator | [dfs/mvtec.py](dfs/mvtec.py), [scripts/train_inpaint.py](scripts/train_inpaint.py) | the same U-Net, class-conditional on (category, defect type) and mask-conditioned (mask + masked image concatenated on the channel axis), trained to inpaint real defects |
| Synthetic data engine | [dfs/synth.py](dfs/synth.py), [scripts/synthesize.py](scripts/synthesize.py) | paints generated defects into **good** images inside real defect-mask shapes, so every synthetic image comes with an exact mask and boxes; a **cut-paste** baseline and an **SD-LoRA** pool use the same plan |
| Stable Diffusion stage | [dfs/sd.py](dfs/sd.py), [scripts/sd_lora.py](scripts/sd_lora.py), [scripts/sd_showcase.py](scripts/sd_showcase.py) | **LoRA / DreamBooth-style** fine-tune of SD 1.5 on MVTec defects (rare token `sks <defect>`, good images as the prior-preservation set); **ControlNet** conditioning from **edge** (Canny), **pose** (OpenPose skeleton) and **mask** (inpaint ControlNet) inputs |
| Downstream | [scripts/downstream.py](scripts/downstream.py) | ResNet-18 defect-type classifier and Faster R-CNN (MobileNetV3-FPN) defect detector trained on real + synthetic data at several mix ratios |
| Experiments, report, demo | [scripts/eval_generation.py](scripts/eval_generation.py), [scripts/report.py](scripts/report.py), [app.py](app.py) | every table and figure below is produced by these; Gradio demo with three tabs |

The only library-provided generative code is the Stable Diffusion stage (diffusers + peft), which the brief asks
for as a fine-tuning exercise. Everything in `dfs/unet.py`, `dfs/diffusion.py` and `dfs/samplers.py` is written
from the equations and checked by unit tests ([tests/test_diffusion.py](tests/test_diffusion.py)). The tests
verify the schedules, forward-process marginals, the x₀↔ε round trip, the posterior against a direct Bayes
derivation, exact recovery of a point mass by both samplers with an oracle denoiser, DDIM determinism, and the CFG
identities (w=0 → unconditional, w=1 → conditional).

## Experiments

**Generation** (CIFAR-10 32×32 class-conditional; CelebA 64×64 unconditional):
1. **DDPM vs DDIM**: DDPM-1000 against DDIM-20/50/100 and DDIM-50 with η=1, measuring quality and seconds per image.
2. **Linear vs cosine schedule**: two networks identical except for β, trained for the same number of steps.
3. **Guidance scale vs diversity**: w ∈ {0, 1, 1.5, 2, 3, 5, 7.5} against FID, KID, CLIP Score and within-class
   CLIP diversity.

**Synthetic data** (MVTec AD bottle, hazelnut, carpet):

4. **Mix ratio**: real only vs real + diffusion defects at 0.5×, 1×, 2× and 4× the real defect count. Two
   baselines run alongside: real + 1× cut-paste (the cheap augmentation the generator has to beat) and real + 1×
   SD-LoRA. A diagnostic arm replaces the real defects with synthetic ones.

### Protocol (why the downstream numbers can be trusted)

* **Leakage-free split.** Per category: `dev` = all MVTec train-good images plus a stratified 50% of the test
  images, and `holdout` = the other 50%. The generators, the LoRA and every downstream model only ever see `dev`.
  `holdout` is used once, for the reported numbers.
* **Same budget per arm.** Every arm trains for the same number of optimiser steps at the same batch size, so
  "more data" never means "more training".
* **Paired comparison.** Each arm is run with the same seeds as the real-only baseline. The headline reports the
  per-(category, seed) difference as mean ± standard error, and calls an effect only when ±2 SE excludes zero.
* **Exact labels for free.** Synthetic defects are painted inside real mask shapes, so the detector's boxes and
  the classifier's labels come from the generation plan, not from a second model.

## Results

<!-- RESULTS:START -->
**Not trained yet.** The code is complete and the whole pipeline passes a small smoke run, but the full training run
(about 9 to 13 hours on a free Colab T4) has not been done, so there are no results to report. `scripts/report.py`
writes them here after the run (see "Reproduce")._
<!-- RESULTS:END -->

## Reproduce

**Colab (recommended, T4):** open [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb) and use
*Runtime → Run all*, again after every disconnect. Everything persists on Google Drive and resumes. The full
pipeline takes roughly 9–13 T4-hours.

**Local GPU:**

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # CUDA torch first, see requirements.txt
python scripts/prepare_data.py cifar10 mvtec celeba
python -m pytest tests                       # diffusion-math checks, CPU, ~5 s
python scripts/run_all.py --smoke            # every stage for a few steps (~10 min)
python scripts/run_all.py                    # the whole project; rerun to resume
python scripts/run_all.py --max-minutes 150  # cap each training stage, then rerun to continue
python app.py                                # Gradio demo at http://127.0.0.1:7860
```

Run profiles ([dfs/profile.py](dfs/profile.py), `DFS_PROFILE=local|colab|smoke`) change only batch sizes,
step counts and sample counts. The network architectures are the same in every profile.

## Design decisions

* **CIFAR-10 is trained at its native 32×32.** The brief says 64×64. Upsampling CIFAR to 64 would add no
  information and would cost about 4× the compute per step. The 64×64 setting is covered by CelebA, and FID on
  CIFAR is conventionally reported at 32×32.
* **FID-N, not FID-50k.** FID is reported with N generated samples against 10k real images (N = 5k on Colab),
  and is comparable only at equal N. Rows sampled at a different N (DDPM is about 20× slower) also report the FID
  of an equal-size subset. KID is unbiased in N and sits next to FID in every table.
* **Small models, honest numbers.** The from-scratch networks are about 7–8M parameters, sized to train in
  hours, not days. Sample quality is well short of published DDPM results. The point is a correct implementation
  and controlled comparisons.
* **Defect inpainting rather than whole-image generation.** A 128×128 window around each defect is generated
  inside a mask and composited into a full-resolution good image. This keeps the 256×256 MVTec context sharp,
  makes labels exact, and lets the diffusion, cut-paste and SD pools share one generation plan.

## Limitations

* MVTec holdout sets are small (about 40–60 images per category, roughly 10 per defect type), so per-category downstream numbers are noisy.
  This is why the headline pools paired differences across categories and seeds.
* Three MVTec categories (bottle, hazelnut, carpet) cover an object with rigid geometry, a natural object, and a
  texture. The other categories are not tested.
* The SD stage relies on pretrained SD 1.5 and ControlNet weights. It is the "fine-tune a foundation model"
  comparison point, not part of the from-scratch claim.
