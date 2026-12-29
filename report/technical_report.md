# Technical Report: CycleGAN for Russian Blue ↔ Grumpy Cat Translation

## 1. Problem and Approach

The task is unpaired image-to-image translation between two cat domains —
Russian Blue cats and Grumpy Cats — using the Grumpify Cat dataset (88 Russian
Blue images, 214 Grumpy Cat images). "Unpaired" means no image exists showing
the same cat in both styles, so a standard supervised translation approach
(pix2pix-style, requiring pixel-aligned input/output pairs) is not applicable.
CycleGAN (Zhu et al., 2017) solves this by training two generator/discriminator
pairs jointly, using **cycle-consistency** to substitute for the missing paired
ground truth.

## 2. Architecture

### 2.1 Generators (G_AB, G_BA)

Each generator follows an encoder → transformer → decoder structure:

- **Encoder**: three convolutional layers, increasing channel depth
  (3 → 64 → 128 → 256) while reducing spatial resolution via stride-2
  convolutions. This trades spatial precision for richer per-position feature
  representation — later layers represent larger, more abstract regions of the
  input with more learned feature channels.
- **Transformer**: 9 residual blocks operating at the compressed 256-channel
  resolution. Each residual block computes `output = input + f(input)`, so the
  default learned behavior is "preserve input, learn only the necessary style
  change" — this is what allows the generator to retain the input cat's pose
  and identity while altering domain-specific style.
- **Decoder**: mirrors the encoder, using transpose convolutions to upsample
  back to the original 256×256×3 resolution, ending in a `Tanh` activation
  (output range [-1, 1]).

All normalization in the generator uses **Instance Normalization** rather than
Batch Normalization, since it normalizes each image independently — appropriate
for a style-transfer task where per-image style statistics matter and should
not be mixed across a batch.

### 2.2 Discriminators (D_A, D_B): PatchGAN

Rather than outputting a single real/fake score for the whole image, each
discriminator is fully convolutional and outputs a grid of scores (e.g. 30×30
for a 256×256 input), each corresponding to roughly a 70×70-pixel patch of the
original image. This forces the generator to produce convincing local texture
everywhere in the image, not just an overall plausible impression, and is
cheaper and more scale-flexible than a discriminator ending in a dense layer.

### 2.3 Loss Functions

Four loss components, computed per training step:

- **Adversarial loss** (MSE, "LSGAN" formulation) — standard real/fake
  classification loss, one pair per domain.
- **Cycle-consistency loss** (L1) — penalizes the difference between a real
  image and its reconstruction after a full A→B→A (or B→A→B) round trip. This
  is the mechanism that substitutes for paired ground truth: it forces the
  generators to preserve enough structural information that translation is
  reversible.
- **Identity loss** (L1) — feeding a generator an image already in its own
  output domain should return that image nearly unchanged. This regularizes
  color/tone preservation and discourages unnecessary stylistic drift.

Loss weighting (baseline): adversarial × 1, cycle × 10, identity × 5.

## 3. Data Preprocessing and Augmentation

- Images resized to 286×286, then randomly cropped to 256×256 (positional
  augmentation).
- Random horizontal flip (p = 0.5).
- Normalized from [0, 255] → [0, 1] (via `ToTensor`) → [-1, 1] (via
  `Normalize(mean=0.5, std=0.5)`), to match the generator's `Tanh` output range.
- **Unpaired sampling**: domain A is indexed via `idx % len(files_A)`; domain B
  is sampled via an independent random index each call, rather than a fixed
  modulo-based pairing — so the A–B combination seen varies across epochs,
  avoiding any spurious fixed correspondence between specific image pairs.

## 4. Training Methodology

- Optimizer: Adam (`lr = 2e-4`, `betas = (0.5, 0.999)`) — one optimizer for
  both generators jointly (`itertools.chain` over their parameters), separate
  optimizers for each discriminator.
- Batch size: 1 (standard for CycleGAN; justified by Instance Normalization
  already operating per-image, so there is little benefit to larger batches
  beyond throughput).
- Weight initialization: conv weights from N(0, 0.02); InstanceNorm scale from
  N(1.0, 0.02), bias at 0 — the initialization scheme used in the original
  paper, chosen for adversarial training stability.
- Each training step updates all four networks in a specific order: (1)
  generate fakes, (2) update both generators jointly using the combined
  adversarial + cycle + identity loss, (3) update D_A using `fake_A.detach()`,
  (4) update D_B using `fake_B.detach()`. The `.detach()` calls are essential —
  without them, gradients computed for a discriminator's loss would
  incorrectly propagate back into the generator that produced its fake input,
  corrupting that generator's next update with a mismatched objective.
- Baseline run: 100 epochs, on a Google Colab T4 GPU.

## 5. Experiments

### Experiment 1 — Baseline (λ_cycle = 10, λ_identity = 5, 100 epochs)

Training was stable throughout, with discriminator losses settling in the
~0.1–0.3 range (neither collapsing toward 0, which would indicate an
overpowering discriminator, nor toward ~0.69, which would indicate the
discriminator reduced to random guessing) and generator loss oscillating in a
~3–4 band rather than monotonically decreasing — expected behavior for
adversarial training, where loss reflects an evolving two-player equilibrium
rather than straightforward convergence.

Visual sample quality improved substantially from early epochs (noisy,
unstructured outputs) through epoch ~50–85 (clear domain-appropriate coloring
and facial structure), after which quality appeared to plateau through epoch
100.

**Observed asymmetry**: the B→A direction (Grumpy Cat → Russian Blue)
consistently produced more convincing, structurally faithful translations than
the A→B direction (Russian Blue → Grumpy Cat), which showed more drift in
facial structure alongside color change. This persisted through the final
epoch and was not a transient early-training artifact.

*Hypothesis*: domain B (Grumpy Cat, 214 images) is both larger and visually
more diverse (varied poses, crops, backgrounds) than domain A (Russian Blue,
88 images, more visually consistent). Translating into a narrower/more
consistent target domain (B→A) is plausibly easier than translating into a
broader, more varied one (A→B).

### Experiment 2 — Increased cycle-loss weight (λ_cycle = 15), warm-started

Generators were warm-started from Experiment 1's final weights; discriminators
were re-initialized; training continued for 20 further epochs with
`λ_cycle` raised from 10 to 15, with cycle losses for each direction logged
separately (rather than only as a combined total) to directly observe the
asymmetry.

**Result**: raising λ_cycle did not resolve the asymmetry — it changed its
character. The A→B direction's failure mode shifted from *excessive structural
drift* (seen under the baseline weighting) to *incomplete stylization*: the
generator applied only minor color changes without adopting the target
domain's characteristic texture, expression, or markings. This is consistent
with stronger cycle-consistency pressure rewarding conservative, easily
reversible outputs — "changing less" is cheaper under a higher cycle-loss
weight, even if it means the adversarial objective (looking convincingly like
the target domain) is satisfied less well.

The B→A direction, by contrast, exhibited a different artifact under the
same change: visible **color/pattern bleed-through**, where the source Grumpy
Cat's dark facial markings remained faintly visible (recolored toward grey)
rather than being fully replaced by uniform Russian Blue coloring — a direct
trade-off between structural fidelity (favored by high cycle-loss weight) and
complete domain-style transfer.

**Conclusion**: this experiment supports the dataset-diversity-imbalance
hypothesis over a simple hyperparameter miscalibration explanation — tuning
λ_cycle shifted *which* artifact appeared in the harder (A→B) direction, but
did not eliminate the underlying asymmetry, suggesting the root cause lies in
the training data's domain imbalance (88 vs. 214 images, differing visual
consistency) rather than being resolvable through loss-weight tuning alone.

## 6. Other Observed Issues

- **Checkerboard/speckle artifacts**: fine-grained speckled noise, occasionally
  with faint color fringing, visible in generated images — a well-documented
  consequence of `ConvTranspose2d`'s uneven, overlapping "stamp" pattern during
  upsampling when kernel size isn't an even multiple of stride. A common
  mitigation (not implemented here, noted as future work) is replacing
  `ConvTranspose2d` with nearest-neighbor/bilinear upsampling followed by a
  stride-1 convolution, which has no overlapping-contribution mechanism.
- **Dataset quality variance**: the Grumpy Cat folder contains some atypical,
  tightly-cropped images (e.g. a close-up of just the nose/muzzle) alongside
  mostly well-framed full-face shots. Since domain B images are sampled
  independently at random each training step, occasional outlier crops produce
  visibly odd individual sample pairs — not indicative of a training failure,
  but a reminder that scraped datasets are not perfectly uniform.
- **Mode collapse check**: multiple distinct real_B inputs were passed through
  G_BA and compared; outputs varied meaningfully with their inputs rather than
  converging to a single fixed output, indicating the model was not exhibiting
  mode collapse at the epochs checked.

## 7. Limitations

- Training data size is small (88 + 214 images total) relative to typical
  CycleGAN datasets (hundreds to thousands of images per domain), which likely
  contributes to both the domain-imbalance asymmetry and the dataset-quality
  variance issues observed.
- The A→B (Russian Blue → Grumpy Cat) direction remains qualitatively weaker
  than B→A under both tested hyperparameter settings.
- `ConvTranspose2d`-based upsampling introduces visible speckle artifacts not
  addressed in this submission.
- Only two hyperparameter configurations were directly compared (λ_cycle = 10
  vs. 15); a narrower sweep (e.g. λ_cycle = 12) was identified as a reasonable
  follow-up but not run, due to time/compute constraints.
- Discriminator checkpoints were not saved (only generators), so true
  training-resumption (vs. warm-starting generators into fresh discriminators)
  was not tested.

## 8. Conclusion

A full CycleGAN pipeline — data loading, model architecture, training loop,
inference, and a minimal API/frontend — was implemented and trained on the
Grumpify Cat dataset. The system produces recognizable, domain-appropriate
translations in both directions, with a clearly identified and investigated
asymmetry between translation directions, traced most plausibly to an
imbalance in training-domain size and visual diversity rather than a
hyperparameter misconfiguration. This conclusion is grounded in a direct
controlled comparison (Experiment 1 vs. Experiment 2) rather than assumed from
a single training run.

examples of  tranlsation 
![alt text](image.png)
![alt text](image-1.png)