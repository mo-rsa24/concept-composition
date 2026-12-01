#!/usr/bin/env python3
"""Paper 1's Method A: a learned interaction term, trained directly by denoising on real joint scenes.

The combined denoiser, in EDM2's denoised-picture form (D is the network's guess of the clean picture, on the -1 to 1 scale):

    D_new(x, sigma) = D_red(x, sigma) + D_blue(x, sigma) - D_empty(x, sigma) + delta(x, sigma, count, D_red, D_blue, D_empty)

The three experts are frozen and called exactly as paper1_sample.plainsum_denoiser calls them: red and blue each told the count k as
EDM2's one-hot class vector, the empty-scene model told nothing. delta is a small U-Net, the only thing trained. Its output is its
raw 3-channel map F multiplied by c_out(sigma) = sigma * 0.5 / sqrt(sigma^2 + 0.25), as EDM2 scales its own network's output
(networks_edm2.py Precond.forward, lines 302 to 310), and F's last convolution starts at zero, so an untrained delta is exactly 0 and
D_new starts as the plain sum exactly.

delta's inputs. Twelve picture channels at 64 by 64: the noisy picture scaled as EDM2's preconditioning scales its input,
c_in(sigma) x = x / sqrt(sigma^2 + 0.25), then D_red, D_blue and D_empty. A conditioning vector from c_noise = log(sigma) / 4 (EDM2's
own noise label) in 32 fixed sine and cosine features, joined with the count as a one-hot of 3, through a two-layer network to 256
values; every residual block takes a scale and shift from it.

delta's shape (plans/paper-1-clevr-touching/plans/05-a-learned-interaction-term.md, "Route C: a correction network"), at base width
w (WIDTH, 96): a 3 by 3 convolution to w channels; two residual blocks at 64 by 64 (w); a 2 by 2 average pool; two residual blocks at
32 by 32 (2w); a nearest upsample to 64 by 64 joined with the earlier w-channel map; two residual blocks at w; a 3 by 3 convolution to
3 channels whose weights and bias start at zero. Each residual block is [GroupNorm with 8 groups, scale and shift, SiLU, 3 by 3
convolution] twice, with a 1 by 1 convolution on the skip when the channel count changes. No attention and no pooling layer over the
whole picture: through its convolutions each output pixel sees a window of 38 by 38 input pixels (measured by the gradient of the
centre pixel with the norms switched off: rows and columns 13 to 50); GroupNorm's per-picture mean and variance add a weak link to
every pixel. Weights (weight_count): 2,968,739 at w = 96; 1,551,555 at the plan's w = 64; 4,838,531 at w = 128. EDM2's learned loss
uncertainty (one value per sigma, the logvar of training_loop.py line 40) adds a linear layer on the same 32 sine and cosine
features: 33 weights, trained with delta, never used when sampling.

Training (the train subcommand). The loss settings are the experts' own, read from the EDM2 code they were trained with:
  sigma = exp(P_mean + P_std * n), n standard normal, fresh per example, P_mean = -0.8 and P_std = 1.6: the edm2-img64-xs preset
          (train_edm2.py line 33), passed to the loss at train_edm2.py line 76; m7_train.sbatch trains every expert with
          --preset=edm2-img64-xs and no --P_mean or --P_std. (EDM2's published -0.4 and 1.0 are its 512-pixel presets.)
  weight lambda(sigma) = (sigma^2 + sigma_data^2) / (sigma * sigma_data)^2 with sigma_data = 0.5 (EDM2Loss, training_loop.py lines
          29 and 37; Precond's default, networks_edm2.py line 281), and the loss lambda / exp(u(sigma)) * (D_new - x0)^2 + u(sigma),
          u the learned uncertainty (training_loop.py line 40). Since lambda = 1 / c_out^2, lambda * (D_new - x0)^2 is
          (F - (x0 - D_sum) / c_out)^2: the plan's denoising target.
  The EDM2 checkout these line numbers are from: git 4bf8162 (the laptop's copy at
  /home/molef/PhD/replications/projective-composition/reference/edm2; the cluster's at paper1_sample.EDM2_DIR).
Ten percent of the positives are held out (every tenth scene in render-index order, identical pictures kept on one side); every
VAL_EVERY updates, and at update 0 (where D_new is the plain sum) and the last update, the validation loss is the weighted squared
error lambda * (D_new - x0)^2, averaged over pixels, scenes and VAL_DRAWS fixed noise draws per scene (no uncertainty term, so the
numbers compare across updates). The checkpoint with the lowest validation loss is kept as interaction.pt; update 0 can win, in
which case the kept delta is zero and Method A is the plain sum.

Sampling (the sample subcommand). paper1_sample.heun with D_new at all 32 steps (63 evaluations) from paper1_sample.starting_noise at
each seed, the plain sum's own starting noise, writing <run>/count-<k>/<seed:06d>.png and timing.jsonl, the layout
paper1_overlap_stats.py and paper1_sample.py contact read. --zero-delta multiplies delta by 0 inside the same denoiser: the plain sum
through this code (the control); with an untrained delta it must write byte-identical pictures to paper1_sample.py plainsum.

The Langevin corrector (--corrector-steps K, --corrector-size 0.05). Copied from the squares toy's rung 6
(toy/squares_toy.py: langevin_step, corrector), itself the inclusive-captions project's toy_caption_corrector: after every Heun step
that lands above sigma 0 (heun's after_step hook, so 31 of the 32 steps), K steps at that sigma of
    x <- x + eta * score + sqrt(2 eta) * z,   score = (D(x, sigma) - x) / sigma^2,   eta = size * sigma^2,
with D the same composed denoiser the row samples with (the plain sum plus delta, or the plain sum under --zero-delta). Each seed's
z comes from its own CPU generator seeded CORRECTOR_SEED_OFFSET + seed (200,000 + seed), drawing (K, 3, 64, 64) per noise level, so a
seed's pictures do not depend on how seeds are batched. K = 0 (the default) passes no hook to heun: the sampler's operations, and
its pictures, are the uncorrected ones byte for byte. Each corrector step is one more denoiser call, so K steps cost 63 + 31 K calls
per picture against the plain sampler's 63.

Adversarial training (train --adv-weight lam; 0, the default, is Method A exactly: no discriminator is built, no extra random
number is drawn, and the training loop runs the same operations in the same order). Ported from the squares toy's L4
(toy/loss_ladder.py: FeatDisc, train_delta_x with adv_weight, run_L4, the L4_* constants), one change from Method A:
  The discriminator (FeatDisc below) reads a picture y re-noised at sigma_d, log-uniform on ADV_SIGMA_D, and the three frozen
  experts' inner decoder features at (y, sigma_d): the 16 by 16 and 8 by 8 decoder blocks paper1_disc.py's head reads (the block
  choice in paper1-first-disc-k64/blocks.json, ADV_BLOCK16 and ADV_BLOCK8), from red, blue and the empty-scene model, each projected
  by a 1 by 1 convolution and joined into a small encoder over c_in(sigma_d) y conditioned on sigma_d and the count. One raw score
  per picture, no bound (as the toy's L4).
  Each update, after Method A's denoising loss is formed on the batch: real joint scenes x0 and the delta's own current one-step
  estimates D_new (the same noise draw n_f re-noises every estimate) go through the discriminator; it takes one Adam step (lr
  ADV_D_LR, betas ADV_D_BETAS) on the hinge loss relu(1 - real) + relu(1 + fake), plus R1 = ADV_R1_EVERY * 0.5 * ADV_R1 *
  |grad_y real score|^2 on real pictures every ADV_R1_EVERY updates. Then delta is trained on the denoising loss plus
  lam * (-score of D_new + sigma_d n_f), the gradient flowing through the frozen experts' features into D_new.
  The expert features of D_new + sigma_d n_f are computed once: the discriminator's step reads them detached, the delta's term reads
  them live. The experts are frozen, so this is the same arithmetic as the toy's two separate passes. To fit a 24 GB card the experts
  run ADV_CHUNK pictures at a time, the live features through gradient checkpointing, and R1 is taken chunk by chunk with the
  gradients added; values and gradients are those of the whole batch at once.
  The discriminator's sigma_d and n_f come from their own CPU generator (seed + ADV_SEED_OFFSET), so the positives, sigmas and noise
  of the denoising loss are the same draws as Method A's at the same seed.
  delta's weights are averaged with EMA ADV_EMA after every update. The validation loss is read on the averaged weights and the
  lowest one is kept as interaction.pt (the kept row); the averaged weights at the last update are interaction-final.pt (the judged
  row, since with an adversarial loss the held-out denoising loss is no longer what is trained), the raw last weights
  interaction-final-raw.pt. Every 250 updates train.json records (update, discriminator loss, mean real score, mean fake score,
  delta's adversarial term).
  Two cheaper options (the toy's L4c, toy/loss_ladder.py run_L4c): --adv-r1-head-only takes R1 with the expert features
  computed without gradients and detached, so R1's gradient reaches y only through the discriminator's pixel path; --adv-experts 2
  has the discriminator read red's and blue's features only. Left out, both are L4 as above.
  The weight is chosen between ADV_WEIGHTS on tuning seeds with the final averaged delta (paper1_tuning_clean.py), as on the toy.

The object-presence term (train --presence-weight lam; 0, the default, is Method A exactly: no mask is built and the training loop
runs the same operations in the same order). One change from Method A, aimed at the blind test's main miss (at 2 objects per colour
Method A drops an object or repaints a small one the other colour, where the paste keeps each expert's objects whole). For each
training example at noise sigma, the red and blue experts' own clean predictions D_red and D_blue (already computed for D_new) each
give an object mask as the region sampler's masks are built (presence_masks: decoded to 0 to 1, more than 0.1 from the mean empty
scene on any channel, dilated 1 pixel). The term is the squared departure of D_new from D_red inside red's mask and outside blue's,
plus that from D_blue inside blue's mask and outside red's, so where the two masks meet (the contact) delta is free. It is weighted
per example by the denoising term's own lambda(sigma) / exp(u) (u detached, so it does not move the learned uncertainty), averaged
over every element, and added times lam. The validation loss and the kept checkpoint stay the denoising loss's alone; train.json
adds presence_curve (the unweighted term and the share of pixels one expert owns alone, per block of 50 updates).

Contact-gated sampling (sample --gate-band W; off by default, and then the sample path is the lines it always was). Method A's
D_new only inside a band where the red and blue objects meet, the region sampler (paper1_sample.region_denoiser) everywhere else:
D = (1 - g) D_region + g D_new. The region sampler's masks are each lone sample's dilated object mask at the seed
(paper1_sample.object_masks on --red-dir and --blue-dir), with the overlap given to the object whose base sits lower under
--gate-overlap lower (the default, as the lower-on-top paste row); g is the overlap of the two dilated masks before that, grown by W
pixels (contact_gate). No new model: the masks come from the lone samples the paste is built from, and delta is the trained one.

High-noise training draws (train --high-noise-share f --high-noise-band lo,hi; f 0, the default, is Method A exactly: no extra
generator is built and the same sigmas are drawn). One change from Method A, aimed at the count, which the literature places at
high noise, where the experts' own draw puts only about 7 percent of examples above sigma 4.5. Each batch's sigmas are drawn as
always; then the last round(f * batch) of them are replaced by draws log-uniform on [lo, hi], from their own CPU generator
(seed + HIGH_NOISE_SEED_OFFSET), so the positives, the noise and the other sigmas are the same draws as Method A's at the same seed.
The validation set and the kept checkpoint's rule are unchanged (the experts' own draw).

A 16 by 16 self-attention block (train --attention16; off by default, and then delta is built and run exactly as above). One change
from Method A, so delta sees the whole picture: after the two residual blocks at 32 by 32 (2w channels), a 2 by 2 average pool to
16 by 16, GroupNorm with the conditioning's scale and shift, one multi-head self-attention over the 256 positions (heads of 64
channels), a 1 by 1 output projection that starts at zero, a nearest upsample to 32 by 32, added to the 32 by 32 map. At the start
the block adds exactly 0. Its layers are built after every other layer, so the other layers' starting weights are Method A's at the
same seed. The checkpoint records attention16, and load_interaction rebuilds the same network.

Weight averaging and periodic checkpoints (train --ema-decay d, --save-every N; both 0 by default, and then training runs exactly as
above). --ema-decay keeps an exponential moving average of delta's weights, updated after every optimiser step as
ema <- ema + (1 - d) (weights - ema), as the squares toy's ema_decay (toy/loss_ladder.py train_delta_x); validation then reads the
averaged weights, interaction.pt keeps the averaged weights with the lowest validation loss, and interaction-final.pt (averaged) and
interaction-final-raw.pt (raw) are written at the last update. --save-every writes the judged weights (averaged under --ema-decay)
as ckpt-<update:06d>.pt every N updates, so a checkpoint can be picked afterwards by count on tuning seeds (paper1_count_read.py
pick). Under --adv-weight the average already exists at ADV_EMA; --ema-decay there replaces its decay.

The correction's strength and told count (sample --delta-scale s, --delta-count c; 1 and the asked count by default, and then the
sample path is the lines it always was). --delta-scale multiplies delta by s at every application (dial probe D1); --delta-count
tells a one-count delta the count c while both experts are still told the asked count k (dial probe D2).

Per-step clean-image predictions (sample --save-step-predictions; off by default). At each of the 32 Heun steps, the composed
denoiser's first evaluation D(x_i, sigma_i) (the clean-image prediction the step moves toward) is decoded as the final picture is
and written to <run>/steps/step-<ii>/count-<k>/<seed:06d>.png. The sampler's arithmetic is untouched, so the final pictures are
byte-identical to a run without the option. paper1_count_read.py settle reads them.

The two-count input (train --two-count; off by default, and then delta is built, trained and sampled exactly as above). One change
from Method A, Paper 1 queue item P1-s: delta is told the red count and the blue count separately, as two one-hots of 3 joined (6
values in place of 3) at its conditioning layer, and its training scenes may hold unequal counts. The positives folder then holds,
beside count-<k>/ (k red and k blue), count-<r>-<b>/ folders of scenes with r red and b blue objects (paper1_mixed_pack.py writes
them); the red expert is told r and the blue expert b, in training and validation alike. When sampling a two-count checkpoint, red
is told k, blue is told blue_k (k when not given), and delta reads both counts (in place of the mean of the two one-hots that a
one-count delta reads). The checkpoint records two_count, and load_interaction rebuilds the same network.

Count dropout (train --count-dropout P; 0, the default, is off, and then no generator is built, nothing is drawn and delta is
trained exactly as above). Paper 1 queue item P1-w, classifier-free guidance applied to the count (supervisor page, 2026-12-01 13:15
UTC). Each training example, with probability P, has its count hidden from delta: delta is given the count 0, the "no count" value,
while the red and blue experts are still told the scene's true counts. Under --two-count both counts are hidden together (red's and
blue's become 0 at once). The "no count" value is an all-zero one-hot: count_onehot maps a count of 0 to three zeros, so delta's
conditioning input is the 32 sine and cosine features followed by zeros (6 under --two-count, 3 otherwise). No weight is added, so
the network, its weight count and its starting weights are those of the run without dropout at the same seed; a valid count always
has exactly one 1 in each one-hot, so the zero vector is never confused with a count, and the conditioning network learns what to
do with it through its bias and the sine and cosine features. Which examples are hidden is drawn from its own CPU generator (seed +
COUNT_DROPOUT_SEED_OFFSET), one uniform per example per update, so the positives, sigmas and noise are the same draws as the run
without dropout at the same seed. The validation loss and the kept checkpoint's rule are unchanged (delta always told the counts).
train.json records the share of examples hidden.

Count guidance (sample --count-guidance W, --count-guidance-steps first-last; W 1, the default, is off, and then the sample path is
the lines it always was, with no extra delta call). On the named sampler steps (default 12-22, the steps where the count becomes
readable on the predicted clean picture and settles, dial probe D3, /datasets/mmolefe/poe_repair_min/paper1/dial-probes/d3/
count-settle.md), every application of delta is replaced by
    delta_guided = delta(x, no count) + W * (delta(x, counts) - delta(x, no count)),
both calls with the same picture inputs (under --delta-applications, the shifted red and blue guesses of that application); delta
as usual on the other steps. Step numbers are paper1_sample.heun's, 0 to 31, as --delta-schedule's; both evaluations of a Heun step
use its number. W 1 is delta itself; W 0 is the delta that never saw a count. Needs a checkpoint trained with --count-dropout above
0 (refused otherwise, since delta's answer to the "no count" value is then untrained). Each guided application costs one more delta
call; the experts are not called again.

What delta reads (train --delta-inputs; "experts", the default, is Method A exactly: the same network, the same starting weights,
the same lines run). Paper 1 queue item P1-z, two controls for whether reading the three experts separately matters (supervisor
page, 2026-12-01 13:58 UTC). The network's shape is Method A's except its first 3 by 3 convolution, whose input channel count follows
what it reads; the checkpoint records delta_inputs, and load_interaction, sample and the in-training monitor rebuild and run it the
same way.
  "sum": delta reads the noisy picture (scaled by c_in, as always) and the plain sum D_red + D_blue - D_empty as one picture, 6 input
  channels in place of 12, so at width w the first convolution has 6 * 9 * w fewer weights (10,368 at width 192). Its output is
  added to the plain sum as in Method A, so an untrained delta is still the plain sum exactly. Under --delta-applications, each
  further pass reads the corrected prediction as its one picture (the same shifted guesses as Method A, summed).
  "none": no expert prediction is read and no plain sum is added. The network's output is the whole denoised picture, through
  EDM2's own preconditioning (networks_edm2.py Precond.forward): D(x, sigma) = c_skip(sigma) x + c_out(sigma) F(c_in(sigma) x;
  sigma, count), with c_skip = sigma_data^2 / (sigma^2 + sigma_data^2). So this control is a small joint denoiser with the experts'
  own parameterisation, trained on the same scenes with the same loss, and differs from Method A only in what it is given and what
  its output is added to. The first convolution reads 3 channels (9 * 9 * w fewer weights than Method A, 15,552 at width 192). The
  last convolution still starts at zero, as EDM2's output gain does, so an untrained network gives c_skip x. The experts are never
  called, in training, validation or sampling (they are loaded only for the decoder the in-training monitor uses), so each update and
  each sampler evaluation skip the three expert passes. Applying the network again (--delta-applications above 1) would read the same
  inputs and give the same value, so it is computed once per evaluation whatever that option says. --zero-delta, --delta-scale and
  --gate-band are refused for it, since there is no plain sum to fall back to.
  Neither control is combined with --adv-weight, --presence-weight or --centre-weight in this code.

In-training evaluation (train --eval-every N; 0, the default, is off, and then nothing below runs or is drawn). paper1_monitor.py:
every N updates, at update 0 and at the last, the judged weights (averaged under --ema-decay) sample --eval-seeds fixed tuning
touching seeds (48 by default, 16 per count, from --eval-split, never evaluation seeds) with delta applied twice per step, and
paper1_count_read's per-seed read gives contact, counts right, both right and mostly purple; W&B gets those as eval/*, a grid, a
per-picture table with a note, and the --eval-reference checkpoint's numbers on the same seeds (read once, cached) as reference/*.
The evaluation draws nothing from the training generators, so the trained weights are the same with it on or off. A launch script
that exports TRAIN_MONITOR=1 (paper1_gpu.sbatch, paper1_train.sbatch) sets N to 1000.

Usage (cluster, through paper1_gpu.sbatch; folders absolute or relative to /datasets/mmolefe/poe_repair_min/paper1/):
  python paper1_interaction.py train --run paper1-methodA-k384 --positives paper1-diag-pack-k384/k384-s1
  python paper1_interaction.py sample --run paper1-methodA-k384-rows --checkpoint paper1-methodA-k384/interaction.pt \
      --split paper1-first-lone-red/split.json --set evaluation --side touching --counts 1,2,3
  python paper1_interaction.py sample --run paper1-methodA-zero-rows --checkpoint paper1-methodA-k384/interaction.pt --zero-delta \
      --split paper1-first-lone-red/split.json --set evaluation --side touching --counts 1,2,3
  python paper1_interaction.py sample --run paper1-methodA-k384-k20-rows --checkpoint paper1-methodA-k384/interaction.pt \
      --corrector-steps 20 --split paper1-first-lone-red/split.json --set evaluation --side touching --counts 1,2,3
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_sample as ps  # noqa: E402
import paper1_disc as pdisc  # noqa: E402

DEV = ps.DEV

# ---------------------------------------------------------------------------------------------------------------------------------------
# The experts' loss settings (see the docstring for where each is read)

P_MEAN, P_STD = -0.8, 1.6     # edm2-img64-xs preset, train_edm2.py line 33
SIGMA_DATA = 0.5              # EDM2Loss and Precond default
LOSS_SOURCE = ("P_mean -0.8 and P_std 1.6 from the edm2-img64-xs preset (EDM2 train_edm2.py line 33, given to EDM2Loss at line 76; "
               "m7_train.sbatch trains the experts with --preset=edm2-img64-xs and no override); sigma_data 0.5 from EDM2Loss "
               "(training/training_loop.py line 29) and Precond (training/networks_edm2.py line 281); weight (sigma^2 + 0.25) / "
               "(0.5 sigma)^2 and the learned uncertainty from training_loop.py lines 37 and 40; EDM2 git 4bf8162")

# Training defaults
UPDATES = 4000
BATCH = 64
LR = 2e-4                     # the plan's route C rate; Adam with EDM2's betas (0.9, 0.99)
BETAS = (0.9, 0.99)
WIDTH = 96
GROUPS = 8
EMB = 256
FOURIER = 32
VAL_NTH = 10                  # every tenth scene (render-index order) is held out: 10 percent
VAL_EVERY = 250
VAL_DRAWS = 4                 # fixed noise draws per held-out scene
VAL_SEED = 12345
LOSS_CURVE_EVERY = 50         # train.json's loss curve: the mean training loss over each block of this many updates
WANDB_ENTITY, WANDB_PROJECT = pdisc.WANDB_ENTITY, pdisc.WANDB_PROJECT

# Adversarial training (--adv-weight; the toy's L4 constants, toy/loss_ladder.py line 95)
ADV_WEIGHTS = (0.003, 0.03)   # the weights tried; the choice is made on tuning seeds with the final averaged delta
ADV_R1, ADV_R1_EVERY = 1.0, 4
ADV_EMA = 0.999
ADV_SIGMA_D = (0.05, 1.0)     # the discriminator's re-noising sigma, log-uniform on this range
ADV_D_LR, ADV_D_BETAS = 2e-4, (0.0, 0.99)
ADV_D_WIDTH, ADV_D_PROJ = 48, 32   # the toy FeatDisc's widths
ADV_BLOCK8, ADV_BLOCK16 = "8x8_block1", "16x16_block3"   # paper1-first-disc-k64/blocks.json's chosen pair
ADV_SEED_OFFSET = 1000        # the discriminator's own generator is seeded seed + this
ADV_CURVE_EVERY = 250
ADV_CHUNK = 8                 # pictures per pass through the experts' features, so the graphs fit a 24 GB card (same arithmetic)

# High-noise training draws (--high-noise-share) and the 16 by 16 attention block (--attention16)
HIGH_NOISE_SEED_OFFSET = 3000 # the replaced sigmas' own generator is seeded seed + this
ATTN_HEAD_CHANNELS = 64

# Count dropout (--count-dropout) and count guidance (--count-guidance)
COUNT_DROPOUT_SEED_OFFSET = 4000  # the hidden-count draws' own generator is seeded seed + this
COUNT_GUIDANCE_STEPS = "12-22"    # dial probe D3: counts readable from step 12, 92 percent settled by step 22


def c_in(sigma):
    return 1 / (SIGMA_DATA ** 2 + sigma ** 2).sqrt()


def c_out(sigma):
    return sigma * SIGMA_DATA / (sigma ** 2 + SIGMA_DATA ** 2).sqrt()


def c_skip(sigma):
    return SIGMA_DATA ** 2 / (sigma ** 2 + SIGMA_DATA ** 2)


DELTA_INPUTS = ("experts", "sum", "none")   # --delta-inputs; "experts" is Method A
DELTA_INPUT_CHANNELS = {"experts": 12, "sum": 6, "none": 3}


def joint_alone(x, sigma, out):
    """--delta-inputs none: the denoised picture c_skip(sigma) x + out, with out = c_out(sigma) F from InteractionNet.forward, as
    EDM2's Precond.forward forms D from its network's output."""
    return c_skip(sigma.float().view(-1, 1, 1, 1)) * x.float() + out


def loss_weight(sigma):
    """EDM2's lambda(sigma) = (sigma^2 + sigma_data^2) / (sigma sigma_data)^2, which is 1 / c_out(sigma)^2."""
    return (sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2


def draw_sigma(n, gen):
    """sigma = exp(P_mean + P_std * n), n standard normal: EDM2Loss's noise levels for edm2-img64-xs."""
    return (torch.randn(n, generator=gen) * P_STD + P_MEAN).exp()


# ---------------------------------------------------------------------------------------------------------------------------------------
# delta


def fourier(sigma):
    """32 fixed sine and cosine features of c_noise = log(sigma) / 4, frequencies 2^0 to 2^7 times pi spread over 16 octave steps."""
    c_noise = sigma.float().log()[:, None] / 4
    freqs = math.pi * 2.0 ** torch.linspace(0, 7, FOURIER // 2, device=sigma.device)
    return torch.cat([(c_noise * freqs).sin(), (c_noise * freqs).cos()], 1)


class Block(nn.Module):
    """[GroupNorm, scale and shift from the conditioning, SiLU, 3 by 3 convolution] twice, plus the skip."""

    def __init__(self, cin, cout, emb=EMB, groups=GROUPS):
        super().__init__()
        self.norm1, self.film1, self.conv1 = nn.GroupNorm(groups, cin), nn.Linear(emb, 2 * cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2, self.film2, self.conv2 = nn.GroupNorm(groups, cout), nn.Linear(emb, 2 * cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, h, e):
        s, b = self.film1(e)[:, :, None, None].chunk(2, 1)
        y = self.conv1(F.silu(self.norm1(h) * (1 + s) + b))
        s, b = self.film2(e)[:, :, None, None].chunk(2, 1)
        y = self.conv2(F.silu(self.norm2(y) * (1 + s) + b))
        return self.skip(h) + y


class Attention16(nn.Module):
    """--attention16: GroupNorm with the conditioning's scale and shift, multi-head self-attention over every position of a 16 by 16
    map, and a 1 by 1 output projection starting at zero, so the block's output starts at exactly 0."""

    def __init__(self, c, emb=EMB, groups=GROUPS):
        super().__init__()
        self.heads = max(1, c // ATTN_HEAD_CHANNELS)
        self.norm, self.film = nn.GroupNorm(groups, c), nn.Linear(emb, 2 * c)
        self.qkv, self.proj = nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h, e):
        n, c, hh, ww = h.shape
        s, b = self.film(e)[:, :, None, None].chunk(2, 1)
        q, k, v = self.qkv(self.norm(h) * (1 + s) + b).reshape(n, 3, self.heads, c // self.heads, hh * ww).unbind(1)
        y = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return self.proj(y.transpose(-1, -2).reshape(n, c, hh, ww))


def count_onehot(count):
    """(n,) counts 1 to 3 to (n, 3) float one-hots, the values F.one_hot(count - 1, 3).float() gives; a count of 0 (the "no count"
    value of --count-dropout and --count-guidance) gives three zeros. Multiplying by exactly 1.0 or 0.0 leaves counts 1 to 3 bit for
    bit as before."""
    c = count.long()
    return F.one_hot((c - 1).clamp(min=0), 3).float() * (c > 0).float()[:, None]


class InteractionNet(nn.Module):
    """delta(x, sigma, count, D_red, D_blue, D_empty) = c_out(sigma) * F(c_in(sigma) x, D_red, D_blue, D_empty; sigma, count)."""

    def __init__(self, width=WIDTH, groups=GROUPS, attention16=False, two_count=False, inputs="experts"):
        super().__init__()
        self.width, w = width, width
        self.attention16 = bool(attention16)
        self.two_count = bool(two_count)                      # --two-count: red's and blue's counts as two one-hots (6 values)
        if inputs not in DELTA_INPUTS:
            raise ValueError(f"inputs must be one of {DELTA_INPUTS}")
        self.inputs = inputs                                  # --delta-inputs: what the first convolution reads
        self.cond = nn.Sequential(nn.Linear(FOURIER + (6 if self.two_count else 3), EMB), nn.SiLU(), nn.Linear(EMB, EMB), nn.SiLU())
        self.conv_in = nn.Conv2d(DELTA_INPUT_CHANNELS[inputs], w, 3, padding=1)
        self.enc = nn.ModuleList([Block(w, w, groups=groups), Block(w, w, groups=groups)])
        self.mid = nn.ModuleList([Block(w, 2 * w, groups=groups), Block(2 * w, 2 * w, groups=groups)])
        self.dec = nn.ModuleList([Block(3 * w, w, groups=groups), Block(w, w, groups=groups)])
        self.conv_out = nn.Conv2d(w, 3, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)
        self.logvar_linear = nn.Linear(FOURIER, 1)            # EDM2's learned loss uncertainty u(sigma); loss only
        nn.init.zeros_(self.logvar_linear.weight)
        nn.init.zeros_(self.logvar_linear.bias)
        if self.attention16:                                  # built last, so every layer above starts as Method A's
            self.attn = Attention16(2 * w, groups=groups)

    def raw(self, x, sigma, count, d_red, d_blue, d_empty):
        """F, the 3-channel map before c_out. sigma (n,), count (n,) in 1 to 3, pictures (n, 3, 64, 64). count may instead be an
        (n, 3) float vector used in place of the one-hot (interaction_denoiser's blue_k: the mean of red's and blue's one-hots).
        Under two_count, count is (n, 2) integers (red's count, blue's count), or (n,) for as many red as blue. A count of 0 is the
        "no count" value (--count-dropout, --count-guidance): its one-hot is all zeros."""
        s4 = sigma.float().view(-1, 1, 1, 1)
        if self.two_count:
            c = count.long() if count.dim() == 2 else torch.stack([count.long(), count.long()], 1)
            onehot = torch.cat([count_onehot(c[:, 0]), count_onehot(c[:, 1])], 1)
        else:
            onehot = count.float() if count.dim() == 2 else count_onehot(count)
        e = self.cond(torch.cat([fourier(sigma.float()), onehot], 1))
        pics = [c_in(s4) * x.float()]
        if self.inputs == "experts":
            pics += [d_red.float(), d_blue.float(), d_empty.float()]
        elif self.inputs == "sum":                            # the plain sum's own operations, as combined() forms it
            pics.append((d_red + d_blue - d_empty).float())
        h = self.conv_in(torch.cat(pics, 1))
        for blk in self.enc:
            h = blk(h, e)
        skip = h
        h = F.avg_pool2d(h, 2)
        for blk in self.mid:
            h = blk(h, e)
        if self.attention16:
            h = h + F.interpolate(self.attn(F.avg_pool2d(h, 2), e), scale_factor=2, mode="nearest")
        h = torch.cat([F.interpolate(h, scale_factor=2, mode="nearest"), skip], 1)
        for blk in self.dec:
            h = blk(h, e)
        return self.conv_out(h)

    def forward(self, x, sigma, count, d_red=None, d_blue=None, d_empty=None):
        return c_out(sigma.float().view(-1, 1, 1, 1)) * self.raw(x, sigma, count, d_red, d_blue, d_empty)

    def logvar(self, sigma):
        return self.logvar_linear(fourier(sigma.float())).view(-1, 1, 1, 1)


def weight_count(model, with_logvar=False):
    """delta's weights; EDM2's uncertainty layer (33 weights) only when asked."""
    return sum(p.numel() for name, p in model.named_parameters() if with_logvar or not name.startswith("logvar_linear"))


# ---------------------------------------------------------------------------------------------------------------------------------------
# The combined denoiser


def expert_guesses(nets, x, sigma, labels, labels_blue=None):
    """D_red, D_blue, D_empty at x, called exactly as plainsum_denoiser calls them (red, then blue, then the empty-scene model).
    labels_blue (default None: blue told `labels`, as red) gives blue its own count label."""
    red, blue, empty = nets
    return red(x, sigma, labels), blue(x, sigma, labels if labels_blue is None else labels_blue), empty(x, sigma, None)


def count_labels(count):
    """The experts' labels for a batch's counts: (n,) counts give (red's one-hot, None), so blue is told red's label exactly as
    before; (n, 2) counts (--two-count) give (red's one-hot, blue's one-hot)."""
    if count.dim() == 2:
        return F.one_hot(count[:, 0].long() - 1, 3).float(), F.one_hot(count[:, 1].long() - 1, 3).float()
    return F.one_hot(count.long() - 1, 3).float(), None


def combined(d_r, d_b, d_e, delta=None, scale=1.0):
    """D_new = (D_red + D_blue - D_empty) + scale * delta, the plain sum's floating-point operations first."""
    plain = (d_r + d_b - d_e).float()
    return plain if delta is None else plain + scale * delta


def interaction_denoiser(nets, model, k, n, zero_delta=False, applications=1, blue_k=None, delta_scale=1.0, delta_k=None,
                         schedule=None, guidance=1.0, guidance_steps=None):
    """D_new for paper1_sample.heun at count k for n pictures; --zero-delta multiplies delta by 0 in the same code path.

    applications > 1 (--delta-applications) applies delta again on the corrected prediction at every evaluation, as Correction
    Training (arXiv 2610.14136) applies its corrector repeatedly. delta reads its base prediction only through the three expert
    guesses, whose plain sum D_red + D_blue - D_empty is the base, so each further pass gives delta the red and blue guesses each
    shifted by half of the correction so far (D_red + c / 2, D_blue + c / 2, D_empty), whose plain sum is the corrected prediction,
    and adds what it returns: D_(j+1) = D_j + delta(x, sigma, count, D_red + c_j / 2, D_blue + c_j / 2, D_empty), c_j = D_j minus
    the plain sum. applications 1 (the default) runs exactly the lines it always ran.

    blue_k (paper1_mixed_counts.py, Paper 1 queue item P1-q; default None: both experts told k, as trained): red is told k and blue
    is told blue_k, and delta, which was trained only on scenes with as many red as blue objects and reads one count, is told the
    mean of the two one-hots (0.5 at k and 0.5 at blue_k) through its conditioning layer, favouring neither colour. A two-count
    delta (--two-count, P1-s) is told both counts instead: (k, blue_k), or (k, k) when blue_k is None.

    delta_scale (sample --delta-scale; default 1.0) multiplies every application of delta: 0 is the plain sum, 1 Method A as
    trained. delta_k (sample --delta-count; default None: delta told k) tells a one-count delta the count delta_k while both
    experts are still told k. Both are dial probes D1 and D2 (supervisor page, 2026-11-30 12:55 UTC).

    schedule (sample --delta-schedule; default None: `applications` at every step) maps a sampler step to its number of
    applications, so the same total number of delta calls can be spent early, in the middle or late (Gemini's front-loading
    suggestion after Correction Training, arXiv 2610.14136; supervisor page, 2026-12-01).

    guidance (sample --count-guidance; default 1.0: off) and guidance_steps (a set of sampler steps): on those steps every
    application of delta is delta(no count) + guidance * (delta(counts) - delta(no count)), the "no count" value being count 0 (see
    the docstring's count guidance). At 1.0 no extra call is made and the lines run are the ones without guidance."""
    labels = ps.one_hot(k, n)
    count = torch.full((n,), k, device=DEV)
    labels_blue = None
    if blue_k is not None:
        labels_blue = ps.one_hot(blue_k, n)
        count = (labels + labels_blue) / 2
    if getattr(model, "two_count", False):
        count = torch.tensor([[k, k if blue_k is None else blue_k]] * n, device=DEV)
    if delta_k is not None:
        if blue_k is not None or getattr(model, "two_count", False):
            raise SystemExit("--delta-count is for a one-count delta with both experts told the same count")
        count = torch.full((n,), delta_k, device=DEV)
    scale = 0.0 if zero_delta else delta_scale
    alone = getattr(model, "inputs", "experts") == "none"
    if alone and scale != 1.0:
        raise SystemExit("a --delta-inputs none checkpoint is the whole denoiser: no --zero-delta or --delta-scale")
    guided = guidance != 1.0
    null = torch.zeros_like(count) if guided else None       # the "no count" value: count 0, an all-zero one-hot
    steps_guided = set(guidance_steps or ())

    def delta(x, sv, step, a, b, e):
        cond = model(x, sv, count, a, b, e)
        if not guided or int(step) not in steps_guided:
            return cond
        free = model(x, sv, null, a, b, e)
        return free + guidance * (cond - free)

    def denoise(x, s, step, second=False):
        sv = s.expand(len(x))
        if alone:                                            # --delta-inputs none: no expert is called, computed once
            return joint_alone(x, sv, delta(x, sv, step, None, None, None))
        d_r, d_b, d_e = expert_guesses(nets, x, sv, labels, labels_blue)
        d = combined(d_r, d_b, d_e, delta(x, sv, step, d_r, d_b, d_e), scale)
        times = applications if schedule is None else schedule.get(int(step), applications)
        if times > 1:
            plain = combined(d_r, d_b, d_e)
            for _ in range(times - 1):
                half = (d - plain) / 2
                d = d + scale * delta(x, sv, step, d_r + half, d_b + half, d_e)
        return d
    return denoise


def parse_schedule(text):
    """'0-15:3,16-31:1' -> {0: 3, ..., 15: 3, 16: 1, ..., 31: 1}; None or '' -> None."""
    if not text:
        return None
    out = {}
    for part in text.split(","):
        span, times = part.split(":")
        first, last = (int(v) for v in span.split("-")) if "-" in span else (int(span), int(span))
        if int(times) < 1 or first > last:
            raise SystemExit(f"--delta-schedule: bad part {part!r}")
        out.update({i: int(times) for i in range(first, last + 1)})
    return out


def parse_steps(text):
    """'12-22' -> {12, ..., 22}; '5' -> {5}; '0-3,10-12' -> {0, 1, 2, 3, 10, 11, 12}. Steps must lie in 0 to STEPS - 1."""
    out = set()
    for part in text.split(","):
        first, last = (int(v) for v in part.split("-")) if "-" in part else (int(part), int(part))
        if not 0 <= first <= last < ps.STEPS:
            raise SystemExit(f"--count-guidance-steps: bad part {part!r} (steps 0 to {ps.STEPS - 1})")
        out.update(range(first, last + 1))
    return out


def contact_gate(mask_red, mask_blue, width):
    """The gate for --gate-band: 1 inside the band where the red and blue objects meet, 0 elsewhere; (n, 1, 64, 64).

    The band starts from paper1_sample.overlap_band, the overlap of the two lone samples' dilated object masks (before the lower
    object is given the overlap), about 2 pixels wide at a contact, and is grown by `width` pixels in every direction (a square
    max pool of side 2 width + 1). width 0 is the overlap itself. A seed whose lone samples do not meet has an empty gate."""
    band = ps.overlap_band(mask_red, mask_blue)
    if width > 0:
        band = F.max_pool2d(band, 2 * width + 1, 1, width)
    return (band > 0).float()


def gated_denoiser(nets, model, k, n, mask_red, mask_blue, gate, zero_delta=False):
    """--gate-band: Method A's D_new inside the gate, the region sampler's D everywhere else:

        D = (1 - g) * [M_red D_red + M_blue D_blue + (1 - M_red - M_blue) D_empty] + g * [D_red + D_blue - D_empty + delta]

    with M_red and M_blue the region sampler's masks (paper1_sample.region_denoiser, the same lone-sample object masks) and g the
    contact gate. The three experts and delta are each called once per evaluation, with delta given the same inputs as ungated
    Method A, so inside the gate the value is Method A's exactly and outside it the region sampler's exactly."""
    if getattr(model, "inputs", "experts") == "none":
        raise SystemExit("--gate-band is not for a --delta-inputs none checkpoint")
    labels = ps.one_hot(k, n)
    count = torch.full((n,), k, device=DEV)
    scale = 0.0 if zero_delta else 1.0

    def denoise(x, s, step, second=False):
        sv = s.expand(len(x))
        d_r, d_b, d_e = expert_guesses(nets, x, sv, labels)
        region = (mask_red * d_r + mask_blue * d_b + (1 - mask_red - mask_blue) * d_e).float()
        joint = combined(d_r, d_b, d_e, model(x, sv, count, d_r, d_b, d_e), scale)
        return (1 - gate) * region + gate * joint
    return denoise


def gate_masks(args, k, batch, empty):
    """The region sampler's two masks and the contact gate for one batch, from the lone folders (see cmd_sample)."""
    raw_r = ps.object_masks(args.red_dir, k, batch, empty)
    raw_b = ps.object_masks(args.blue_dir, k, batch, empty)
    m_r, m_b = raw_r, raw_b
    if args.gate_overlap == "lower":
        m_r, m_b = ps.lower_owns_overlap(raw_r, raw_b, ps.object_bases(args.red_dir, k, batch, empty),
                                         ps.object_bases(args.blue_dir, k, batch, empty))
    return m_r, m_b, contact_gate(raw_r, raw_b, args.gate_band)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The Langevin corrector (toy/squares_toy.py rung 6; see the docstring)

CORRECTOR_SIZE = 0.05
CORRECTOR_SEED_OFFSET = 200000


def langevin_step(denoise, x, s, size, noise, step=0):
    """One corrector step at sigma s: x + eta score + sqrt(2 eta) noise, score = (D(x, s) - x) / s^2, eta = size s^2."""
    score = (denoise(x, s, step, True) - x) / s ** 2
    eta = size * s ** 2
    return x + eta * score + (2 * eta).sqrt() * noise


def corrector(denoise, seeds, steps, size=CORRECTOR_SIZE):
    """paper1_sample.heun's after_step hook: after Heun step i lands at sigma, `steps` Langevin steps at that sigma. At each level
    every seed's own generator draws (steps, 3, 64, 64) noise. With steps 0 nothing is drawn and x is returned untouched."""
    gens = [torch.Generator().manual_seed(CORRECTOR_SEED_OFFSET + int(s)) for s in seeds]
    level = [0]                                              # heun calls the hook once per step, in order, from step 0

    def correct(x, sigma):
        i = level[0]
        level[0] += 1
        if steps == 0:
            return x
        noise = torch.stack([torch.randn(steps, 3, 64, 64, generator=g) for g in gens]).to(x.device)
        for k in range(steps):
            x = langevin_step(denoise, x, sigma, size, noise[:, k], step=i + 1)
        return x
    return correct


# ---------------------------------------------------------------------------------------------------------------------------------------
# Data and the held-out split


def split_scenes(pics, names, nth=VAL_NTH):
    """(train indices, validation indices). Pictures with identical pixels form one group, so a scene rendered twice never sits on
    both sides; groups in order of their smallest render index, every nth group (ranks 0, nth, 2 nth, ...) held out."""
    groups = {}
    for i in range(len(names)):
        key = hashlib.sha256(pics[i].numpy().tobytes()).hexdigest()
        groups.setdefault(key, []).append(i)
    ordered = sorted(groups.values(), key=lambda g: min(pdisc.file_number(names[i]) for i in g))
    val = sorted(i for rank, g in enumerate(ordered) if rank % nth == 0 for i in g)
    train = sorted(set(range(len(names))) - set(val))
    return train, val


def validation_set(pics, counts, gen_seed=VAL_SEED, draws=VAL_DRAWS):
    """Each held-out picture repeated draws times with a fixed sigma and noise, so every validation reading uses the same draws."""
    gen = torch.Generator().manual_seed(gen_seed)
    x0 = pics.repeat(draws, 1, 1, 1)
    sigma = draw_sigma(len(x0), gen)
    noise = torch.randn(x0.shape, generator=gen)
    return x0, (counts.repeat(draws) if counts.dim() == 1 else counts.repeat(draws, 1)), sigma, noise


@torch.no_grad()
def validation_loss(nets, model, val, batch=128):
    """Mean of lambda(sigma) (D_new - x0)^2 over pixels, channels, pictures and draws."""
    x0, counts, sigma, noise = val
    total, n = 0.0, 0
    for i in range(0, len(x0), batch):
        xb, cb, sb = x0[i:i + batch].to(DEV), counts[i:i + batch].to(DEV), sigma[i:i + batch].to(DEV)
        xt = xb + sb.view(-1, 1, 1, 1) * noise[i:i + batch].to(DEV)
        if getattr(model, "inputs", "experts") == "none":   # no expert is called
            d_new = joint_alone(xt, sb, model(xt, sb, cb))
        else:
            d_r, d_b, d_e = expert_guesses(nets, xt, sb, *count_labels(cb))
            d_new = combined(d_r, d_b, d_e, model(xt, sb, cb, d_r, d_b, d_e))
        total += float((loss_weight(sb.view(-1, 1, 1, 1)) * (d_new - xb) ** 2).sum())
        n += xb.numel()
    return total / max(1, n)


def presence_masks(d, empty):
    """An expert's object mask from its own clean prediction d (n, 3, 64, 64) on the -1 to 1 scale: the pixel the EDM2 encoder would
    decode (d * 127.5 + 128) / 255, on 0 to 1, differs from the mean empty scene `empty` (1, 3, 64, 64) by more than
    paper1_sample.MASK_THRESHOLD (0.1) on any channel, then dilated by 1 pixel, as paper1_sample.object_masks builds the region
    sampler's masks from finished lone samples. Returns (n, 1, 64, 64) of 0 and 1."""
    pixels = ((d.float() * 127.5 + 128) / 255).clamp(0, 1)
    mask = ((pixels - empty).abs().amax(1, keepdim=True) > ps.MASK_THRESHOLD).float()
    return (F.max_pool2d(mask, 3, 1, 1) > 0).float()


def presence_error(d_new, d_r, d_b, empty):
    """The object-presence term's per-element error before weighting: inside the red expert's own mask and outside the blue
    expert's, (D_new - D_red)^2; inside blue's own mask and outside red's, (D_new - D_blue)^2; zero elsewhere, so where the two masks
    meet delta is free. Also returns the share of pixels each expert owns alone, for the log."""
    m_r, m_b = presence_masks(d_r, empty), presence_masks(d_b, empty)
    own_r, own_b = m_r * (1 - m_b), m_b * (1 - m_r)
    err = own_r * (d_new - d_r.float()) ** 2 + own_b * (d_new - d_b.float()) ** 2
    return err, float(own_r.mean() + own_b.mean())


def training_loss(nets, model, x0, count, sigma, noise, return_d=False, presence=None, delta_count=None):
    """EDM2Loss on D_new: lambda / exp(u) * (D_new - x0)^2 + u, averaged over every element; the experts run without gradients.
    With return_d, also D_new itself (with its graph), for the adversarial term. delta_count (--count-dropout; default None: delta
    told `count`) is the count delta is told, with 0 where it is hidden; the experts are always told `count`.

    presence = (weight, mean empty scene (1, 3, 64, 64) on 0 to 1): add weight * mean of [lambda / exp(u)] * presence_error, with
    u detached there so the presence term does not move the learned uncertainty. The per-noise weighting is the denoising term's own,
    so `weight` is the presence term's size relative to the denoising term at every noise level. Returns (loss, d_new or None,
    (presence value, owned share)) when presence is given. presence None (the default) runs exactly the lines it always ran."""
    s4 = sigma.view(-1, 1, 1, 1)
    xt = x0 + s4 * noise
    if getattr(model, "inputs", "experts") == "none":       # --delta-inputs none: the whole denoiser, no expert is called
        if presence is not None:
            raise SystemExit("--presence-weight is not for --delta-inputs none")
        d_new = joint_alone(xt, sigma, model(xt, sigma, count if delta_count is None else delta_count))
    else:
        with torch.no_grad():
            d_r, d_b, d_e = expert_guesses(nets, xt, sigma, *count_labels(count))
        d_new = combined(d_r, d_b, d_e, model(xt, sigma, count if delta_count is None else delta_count, d_r, d_b, d_e))
    logvar = model.logvar(sigma)
    loss = ((loss_weight(s4) / logvar.exp()) * (d_new - x0) ** 2 + logvar).mean()
    if presence is None:
        return (loss, d_new) if return_d else loss
    weight, empty = presence
    err, owned = presence_error(d_new, d_r, d_b, empty)
    term = ((loss_weight(s4) / logvar.detach().exp()) * err).mean()
    return loss + weight * term, (d_new if return_d else None), (float(term.detach()), owned)


# ---------------------------------------------------------------------------------------------------------------------------------------
# The discriminator for adversarial training (the toy's FeatDisc on CLEVR; see the docstring)


class FeatDisc(nn.Module):
    """Scores a picture y at re-noising level sigma_d and count k. The three frozen experts (red and blue told k, the empty-scene
    model told nothing) run on (y, sigma_d) up to their 16 by 16 decoder block; their ADV_BLOCK16 outputs, joined, are projected by
    a 1 by 1 convolution and joined to the pixel encoder at 16 by 16, and their ADV_BLOCK8 outputs likewise at 8 by 8. The pixel
    encoder: c_in(sigma_d) y, a 3 by 3 convolution to w channels at 64 by 64, a residual block, then average pools and residual
    blocks at 32 (w), 16 (2w, with the 16 by 16 features) and 8 (2w, with the 8 by 8 features), the mean over the grid and one
    linear layer. Gradients flow through the frozen experts to y."""

    def __init__(self, nets, w=ADV_D_WIDTH, proj=ADV_D_PROJ, experts=3):
        super().__init__()
        self._feats = [pdisc.ExpertFeatures(n, (ADV_BLOCK8, ADV_BLOCK16)) for n in list(nets)[:experts]]   # 2: red and blue only
        with torch.no_grad():                                   # the feature widths, read from one picture
            f = self.features(torch.zeros(1, 3, 64, 64, device=DEV), torch.ones(1, device=DEV), torch.ones(1, device=DEV))
        c16, c8 = f[0].shape[1], f[1].shape[1]
        self.cond = nn.Sequential(nn.Linear(FOURIER + 3, EMB), nn.SiLU(), nn.Linear(EMB, EMB), nn.SiLU())
        self.p16, self.p8 = nn.Conv2d(c16, proj, 1), nn.Conv2d(c8, proj, 1)
        self.conv_in = nn.Conv2d(3, w, 3, padding=1)
        self.b64, self.b32 = Block(w, w), Block(w, w)
        self.b16, self.b8 = Block(w + proj, 2 * w), Block(2 * w + proj, 2 * w)
        self.lin = nn.Linear(2 * w, 1)
        self.feature_channels = (c16, c8)

    def features(self, y, sigma, count, checkpointed=False):
        """(the joined 16 by 16 maps, the joined 8 by 8 maps) of red, blue and empty at (y, sigma), ADV_CHUNK pictures at a time.
        checkpointed: keep only each chunk's inputs and run the expert again during the backward pass (gradient checkpointing),
        so the graph through the experts is held for one expert and one chunk at a time; the values and gradients are the same."""
        labels = F.one_hot(count.long() - 1, 3).float()
        use_ckpt = checkpointed and torch.is_grad_enabled() and y.requires_grad
        out16, out8 = [], []
        for i in range(0, len(y), ADV_CHUNK):
            per = []
            for fx, lab in zip(self._feats, (labels, labels, None)):
                fn = lambda yy, ss, ll, fx=fx: tuple(fx(yy, ss, ll)[b] for b in (ADV_BLOCK16, ADV_BLOCK8))
                a = (y[i:i + ADV_CHUNK], sigma[i:i + ADV_CHUNK], None if lab is None else lab[i:i + ADV_CHUNK])
                per.append(torch.utils.checkpoint.checkpoint(fn, *a, use_reentrant=False) if use_ckpt else fn(*a))
            out16.append(torch.cat([f[0] for f in per], 1))
            out8.append(torch.cat([f[1] for f in per], 1))
        return torch.cat(out16), torch.cat(out8)

    def head(self, y, feats, sigma, count):
        e = self.cond(torch.cat([fourier(sigma.float()), F.one_hot(count.long() - 1, 3).float()], 1))
        h = self.b64(self.conv_in(c_in(sigma.float().view(-1, 1, 1, 1)) * y.float()), e)
        h = self.b32(F.avg_pool2d(h, 2), e)
        h = self.b16(torch.cat([F.avg_pool2d(h, 2), self.p16(feats[0])], 1), e)
        h = self.b8(torch.cat([F.avg_pool2d(h, 2), self.p8(feats[1])], 1), e)
        return self.lin(h.mean((2, 3)))[:, 0]

    def forward(self, y, sigma, count):
        return self.head(y, self.features(y, sigma, count), sigma, count)


class Adversary:
    """The discriminator, its optimiser and its own generator; step() runs one update's discriminator step and returns delta's
    adversarial term (with its graph to D_new) and the numbers recorded."""

    def __init__(self, nets, seed, r1_head_only=False, experts=3):
        self.disc = FeatDisc(nets, experts=experts).to(DEV)
        self.r1_head_only = r1_head_only
        self.opt = torch.optim.Adam(self.disc.parameters(), lr=ADV_D_LR, betas=ADV_D_BETAS)
        self.gen = torch.Generator().manual_seed(seed + ADV_SEED_OFFSET)
        self.lo, self.hi = math.log(ADV_SIGMA_D[0]), math.log(ADV_SIGMA_D[1])

    def step(self, update, x0, count, d_new):
        n = len(x0)
        sd = torch.empty(n).uniform_(self.lo, self.hi, generator=self.gen).exp().to(DEV)
        n_r = torch.randn(x0.shape, generator=self.gen).to(DEV)
        n_f = torch.randn(x0.shape, generator=self.gen).to(DEV)
        s4 = sd.view(-1, 1, 1, 1)
        y_r = x0 + s4 * n_r
        y_f = d_new + s4 * n_f                                   # with its graph to delta
        r1 = update % ADV_R1_EVERY == 0
        f_f = self.disc.features(y_f, sd, count, checkpointed=True)
        with torch.no_grad():
            f_r = self.disc.features(y_r, sd, count)
        self.disc.requires_grad_(True)
        l_r = self.disc.head(y_r, f_r, sd, count)
        l_f = self.disc.head(y_f.detach(), tuple(f.detach() for f in f_f), sd, count)
        loss_d = F.relu(1 - l_r).mean() + F.relu(1 + l_f).mean()
        self.opt.zero_grad(set_to_none=True)
        loss_d.backward()
        loss_d = float(loss_d.detach())
        if r1 and self.r1_head_only:  # R1 through the head only: the real features above are detached, so y reaches it by pixels
            yg = y_r.detach().requires_grad_(True)
            g, = torch.autograd.grad(self.disc.head(yg, f_r, sd, count).sum(), yg, create_graph=True)
            term = ADV_R1_EVERY * 0.5 * ADV_R1 * g.pow(2).flatten(1).sum(1).mean()
            term.backward()
            loss_d += float(term.detach())
        elif r1:                     # R1 on real pictures, chunk by chunk; each chunk's share of the batch mean, gradients added
            for i in range(0, n, ADV_CHUNK):
                yc = y_r[i:i + ADV_CHUNK].detach().requires_grad_(True)
                lc = self.disc(yc, sd[i:i + ADV_CHUNK], count[i:i + ADV_CHUNK])
                g, = torch.autograd.grad(lc.sum(), yc, create_graph=True)
                term = ADV_R1_EVERY * 0.5 * ADV_R1 * g.pow(2).flatten(1).sum(1).sum() / n
                term.backward()
                loss_d += float(term.detach())
        self.opt.step()
        self.disc.requires_grad_(False)
        g_adv = -self.disc.head(y_f, f_f, sd, count).mean()
        return g_adv, (loss_d, float(l_r.detach().mean()), float(l_f.detach().mean()), float(g_adv.detach()))


# ---------------------------------------------------------------------------------------------------------------------------------------
# Checkpoint


def save_checkpoint(path, model, settings, update, val):
    torch.save({"delta": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "width": model.width,
                "groups": GROUPS, "update": update, "validation_loss": val, "settings": settings,
                **({"attention16": True} if model.attention16 else {}), **({"two_count": True} if model.two_count else {}),
                **({"delta_inputs": model.inputs} if getattr(model, "inputs", "experts") != "experts" else {})}, path)


def load_interaction(path):
    """interaction.pt to an InteractionNet on DEV in eval mode with no gradients, and the checkpoint's record."""
    ckpt = torch.load(path, map_location="cpu")
    model = InteractionNet(ckpt["width"], ckpt.get("groups", GROUPS), attention16=ckpt.get("attention16", False),
                           two_count=ckpt.get("two_count", False), inputs=ckpt.get("delta_inputs", "experts"))
    model.load_state_dict(ckpt["delta"])
    return model.to(DEV).eval().requires_grad_(False), {k: v for k, v in ckpt.items() if k != "delta"}


# ---------------------------------------------------------------------------------------------------------------------------------------
# train


def load_two_count_folder(folder):
    """--two-count positives: count-<k>/ (k red and k blue) and count-<r>-<b>/ (r red, b blue, r not equal to b), as (pictures on
    -1 to 1, (n, 3, 64, 64)), counts (n, 2) of (red, blue), names ("count-<...>/<file>"). File numbers must be unique across folders."""
    pics, counts, names = [], [], []
    subs = [(f"count-{k}", k, k) for k in ps.COUNTS] + [(f"count-{r}-{b}", r, b) for r in ps.COUNTS for b in ps.COUNTS if r != b]
    for sub, r, b in subs:
        d = Path(folder) / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.png")):
            pics.append(np.asarray(Image.open(p).convert("RGB")))
            counts.append((r, b))
            names.append(f"{sub}/{p.name}")
    if not pics:
        raise SystemExit(f"no pictures under {folder}/count-<k>/ or count-<r>-<b>/")
    numbers = [pdisc.file_number(n) for n in names]
    if len(set(numbers)) != len(numbers):
        raise SystemExit("--two-count positives: file numbers repeat across count folders")
    x = torch.from_numpy(np.stack(pics)).permute(0, 3, 1, 2).float() / 127.5 - 1
    return x, torch.tensor(counts), names


CENTRE_MAPS = ps.PAPER1_ROOT / "paper1-pack-joint4-touching" / "centre-maps.pt"   # paper1_centre_maps.py build


def centre_maps(names, path=CENTRE_MAPS):
    """--centre-weight's targets for the training scenes `names` (count-<k>/<file>.png): each scene's red and blue object-centre
    maps (n, 2, 64, 64), read from paper1_centre_maps.py's file (Gaussian bumps of 1.5 pixels, peak 1, at each object's visible
    centre, from the renders' own per-object masks). Returns (maps, objects per scene found in the file's record)."""
    saved = torch.load(path)
    where = {n: i for i, n in enumerate(saved["names"])}
    missing = [n for n in names if n not in where]
    if missing:
        raise SystemExit(f"{len(missing)} training scenes have no centre map in {path}, first {missing[0]}")
    return saved["maps"][[where[n] for n in names]].float(), saved


def wandb_labels(args):
    """wandb.init's name, notes, tags and group from --wandb-title, --wandb-notes, --wandb-tags and --wandb-group. With none given
    (the default) this is {"name": args.run}, the call made before these flags existed. A title keeps the folder's code name in the
    run's config (code_name) and as the tag code:<run>, so the plain title can be searched back to the folder."""
    out = {"name": args.run}
    title, notes = getattr(args, "wandb_title", None), getattr(args, "wandb_notes", None)
    tags = [t.strip() for t in (getattr(args, "wandb_tags", None) or "").split(",") if t.strip()]
    group = getattr(args, "wandb_group", None)
    if title:
        out["name"] = title
        tags = tags + [f"code:{args.run}"]
    if notes:
        out["notes"] = notes
    if tags:
        out["tags"] = tags
    if group:
        out["group"] = group
    return out


def cmd_train(args):
    folder = ps.run_dir(args)
    pos_dir = pdisc.resolve(args.root, args.positives)
    pics, counts, names = load_two_count_folder(pos_dir) if args.two_count else pdisc.load_folder(pos_dir)
    train_idx, val_idx = split_scenes(pics, names)
    shared = {names[i] for i in train_idx} & {names[i] for i in val_idx}
    if shared:
        raise SystemExit(f"{len(shared)} scenes on both sides of the split")
    tr_x, tr_c = pics[train_idx], counts[train_idx]
    val = validation_set(pics[val_idx], counts[val_idx])
    nets, encoder = ps.load_three(args)

    torch.manual_seed(args.seed)
    if args.two_count:
        if args.adv_weight > 0 or args.presence_weight > 0:
            raise SystemExit("--two-count is not combined with --adv-weight or --presence-weight in this code")
        model = InteractionNet(args.width, attention16=args.attention16, two_count=True, inputs=args.delta_inputs).to(DEV).train()
    else:
        model = (InteractionNet(args.width, attention16=True, inputs=args.delta_inputs) if args.attention16
                 else InteractionNet(args.width, inputs=args.delta_inputs)).to(DEV).train()
    if args.delta_inputs != "experts" and (args.adv_weight > 0 or args.presence_weight > 0 or args.centre_weight > 0):
        raise SystemExit("--delta-inputs sum or none is not combined with --adv-weight, --presence-weight or --centre-weight in this code")
    centre = None
    if args.centre_weight < 0:
        raise SystemExit("--centre-weight must be 0 or more")
    if args.centre_weight > 0:                               # the object-centre head (P1-n); nothing here at 0
        if args.adv_weight > 0 or args.presence_weight > 0 or args.two_count:
            raise SystemExit("--centre-weight is not combined with --adv-weight, --presence-weight or --two-count in this code")
        head = nn.Conv2d(args.width, 2, 1).to(DEV).train()  # built after delta, so delta starts as Method A's at the same seed
        feats = {}
        model.dec[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("h", o))
        maps, saved_maps = centre_maps([names[i] for i in train_idx], args.centre_maps)
        centre = (args.centre_weight, head, feats, maps)
        opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=args.lr, betas=BETAS)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=BETAS)
    settings = {"positives": args.positives, "positives_count": len(names), "train_scenes": len(train_idx),
                "validation_scenes": len(val_idx), "validation_names": [names[i] for i in val_idx],
                "split_rule": f"identical pictures grouped; groups in render-index order; every {VAL_NTH}th group (ranks 0, {VAL_NTH}, ...) held out",
                "updates": args.updates, "batch": args.batch, "lr": args.lr, "betas": list(BETAS), "seed": args.seed, "width": args.width,
                "groups": GROUPS, "P_mean": P_MEAN, "P_std": P_STD, "sigma_data": SIGMA_DATA, "loss_source": LOSS_SOURCE,
                "val_every": args.val_every, "val_draws": VAL_DRAWS, "val_seed": VAL_SEED,
                "delta_weights": weight_count(model), "uncertainty_weights": weight_count(model, True) - weight_count(model),
                "red_net": args.red_net, "blue_net": args.blue_net, "empty_net": args.empty_net}
    adv = args.adv_weight > 0
    if args.adv_weight < 0:
        raise SystemExit("--adv-weight must be 0 or more")
    if args.ema_decay < 0 or args.ema_decay >= 1 or args.save_every < 0:
        raise SystemExit("--ema-decay must be in [0, 1) and --save-every 0 or more")
    use_ema = adv or args.ema_decay > 0
    decay = args.ema_decay if args.ema_decay > 0 else ADV_EMA
    ema, adversary, judged = None, None, model
    if args.ema_decay > 0:
        settings.update({"ema_decay": args.ema_decay, "judged": "EMA weights: interaction.pt the lowest validation loss, "
                                                                "interaction-final.pt the last update"})
    if args.save_every > 0:
        settings.update({"save_every": args.save_every})
    if use_ema:
        ema = copy.deepcopy(model).requires_grad_(False)
        judged = ema
    if adv:                                                  # adversarial training (see the docstring); nothing here at 0
        adversary = Adversary(nets, args.seed, r1_head_only=args.adv_r1_head_only, experts=args.adv_experts)
        settings.update({"adv_weight": args.adv_weight, "adv_r1": ADV_R1, "adv_r1_every": ADV_R1_EVERY, "adv_ema": ADV_EMA,
                         "adv_sigma_d": list(ADV_SIGMA_D), "adv_d_lr": ADV_D_LR, "adv_d_betas": list(ADV_D_BETAS),
                         "adv_d_width": ADV_D_WIDTH, "adv_d_proj": ADV_D_PROJ, "adv_blocks": [ADV_BLOCK16, ADV_BLOCK8],
                         "adv_feature_channels": list(adversary.disc.feature_channels),
                         "adv_d_weights": sum(p.numel() for p in adversary.disc.parameters()),
                         "adv_seed": args.seed + ADV_SEED_OFFSET, "adv_loss": "hinge",
                         "adv_r1_head_only": bool(args.adv_r1_head_only), "adv_experts": args.adv_experts,
                         "judged": "interaction-final.pt, the EMA weights at the last update; interaction.pt keeps the EMA "
                                   "weights with the lowest validation loss"})
    if args.presence_weight < 0:
        raise SystemExit("--presence-weight must be 0 or more")
    presence = None
    if args.presence_weight > 0:                             # the object-presence term (see the docstring); nothing here at 0
        if adv:
            raise SystemExit("--presence-weight and --adv-weight are not combined in this code")
        empty01 = ps.load_mean_empty(args.presence_mean_empty).permute(2, 0, 1)[None].float().to(DEV)
        presence = (args.presence_weight, empty01)
        settings.update({"presence_weight": args.presence_weight, "presence_mean_empty": args.presence_mean_empty,
                         "presence_mask": f"expert's own clean prediction decoded to 0-1, > {ps.MASK_THRESHOLD} from the mean empty "
                                          "scene on any channel, dilated 1 pixel; red's alone and blue's alone, contact free",
                         "presence_weighting": "lambda(sigma) / exp(u) with u detached, the denoising term's own"})
    if not 0 <= args.high_noise_share <= 1:
        raise SystemExit("--high-noise-share must be between 0 and 1")
    high = None
    if args.high_noise_share > 0:                            # high-noise training draws (see the docstring); nothing here at 0
        lo, hi = (float(v) for v in args.high_noise_band.split(","))
        if not 0 < lo < hi:
            raise SystemExit("--high-noise-band must be lo,hi with 0 < lo < hi")
        high = (round(args.high_noise_share * args.batch), math.log(lo), math.log(hi),
                torch.Generator().manual_seed(args.seed + HIGH_NOISE_SEED_OFFSET))
        settings.update({"high_noise_share": args.high_noise_share, "high_noise_band": [lo, hi],
                         "high_noise_per_batch": high[0], "high_noise_seed": args.seed + HIGH_NOISE_SEED_OFFSET,
                         "high_noise_rule": "the last high_noise_per_batch sigmas of each batch replaced by log-uniform draws on "
                                            "the band; validation and the kept checkpoint unchanged"})
    if not 0 <= args.count_dropout < 1:
        raise SystemExit("--count-dropout must be at least 0 and below 1")
    drop, hidden = None, [0, 0]                              # hidden: examples with the count hidden, examples drawn
    if args.count_dropout > 0:                               # count dropout (see the docstring); nothing here at 0
        if adv or presence is not None or centre is not None:
            raise SystemExit("--count-dropout is not combined with --adv-weight, --presence-weight or --centre-weight in this code")
        drop = torch.Generator().manual_seed(args.seed + COUNT_DROPOUT_SEED_OFFSET)
        settings.update({"count_dropout": args.count_dropout, "count_dropout_seed": args.seed + COUNT_DROPOUT_SEED_OFFSET,
                         "count_dropout_rule": "each training example, with this probability, has delta told the count 0 (an "
                                               "all-zero one-hot; under two_count both counts at once) while the experts are told "
                                               "the true counts; validation always tells delta the counts"})
    if args.two_count:
        per = {}
        for r, b in counts.tolist():
            per[f"red{r}-blue{b}"] = per.get(f"red{r}-blue{b}", 0) + 1
        settings.update({"two_count": True, "positives_per_combination": dict(sorted(per.items())),
                         "two_count_rule": "delta's conditioning reads red's and blue's counts as two one-hots joined (6 values); "
                                           "red is told red's count and blue blue's, in training and validation"})
    if centre is not None:
        settings.update({"centre_weight": args.centre_weight,
                         "centre_head": f"a 1 by 1 convolution from delta's last 64 by 64 block ({args.width} channels) to 2 maps, red's "
                                        "and blue's object centres; trained with delta, not saved in interaction.pt, never used when sampling",
                         "centre_loss": "centre_weight times the mean squared error of the two maps over pixels and scenes, at every noise "
                                        "level of the batch",
                         "centre_maps": args.centre_maps, "centre_blob_pixels": saved_maps["blob_pixels"],
                         "centre_maps_mask_check": {"scenes": saved_maps["mask_check"]["scenes"],
                                                    "mismatched": len(saved_maps["mask_check"]["mismatched"])}})
    if args.delta_inputs != "experts":                       # P1-z (see the docstring); nothing here for Method A
        fewer = (DELTA_INPUT_CHANNELS["experts"] - DELTA_INPUT_CHANNELS[args.delta_inputs]) * 9 * args.width   # first conv only
        method_a = weight_count(model) + fewer
        settings.update({"delta_inputs": args.delta_inputs, "delta_input_channels": DELTA_INPUT_CHANNELS[args.delta_inputs],
                         "method_a_weights_same_width": method_a, "weights_fewer_than_method_a": method_a - weight_count(model),
                         "delta_inputs_rule": {
                             "sum": "the network reads c_in x and the plain sum D_red + D_blue - D_empty as one picture (6 channels); "
                                    "its output is added to the plain sum, as Method A's",
                             "none": "the network reads c_in x only (3 channels) and is the whole denoiser: D = c_skip x + c_out F, "
                                     "EDM2's preconditioning; no expert is called and no plain sum is added; the validation "
                                     "loss at update 0 is that of c_skip x, not the plain sum"}[args.delta_inputs]})
    if args.attention16:
        settings.update({"attention16": True, "attention_heads": model.attn.heads,
                         "attention_weights": sum(p.numel() for p in model.attn.parameters())})
    print(json.dumps({k: v for k, v in settings.items() if k != "validation_names"}), flush=True)
    wb = None
    if args.wandb:
        try:
            import wandb
            wb = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, job_type="paper1-methodA",
                            config={k: v for k, v in settings.items() if k != "validation_names"}, **wandb_labels(args))
            if getattr(args, "wandb_title", None):
                wb.config.update({"code_name": args.run})
        except Exception as error:   # the curves still go to train.json
            print(json.dumps({"wandb": f"not logging: {error}"}), flush=True)
    monitor = None
    if args.eval_every > 0:                                  # in-training evaluation (paper1_monitor.py); nothing here at 0
        import paper1_monitor
        monitor = paper1_monitor.MethodAMonitor(nets, encoder, folder, wb, seeds=args.eval_seeds, split=args.eval_split,
                                                reference=args.eval_reference)
        if wb is not None:
            wb.config.update({"eval_every": args.eval_every, "eval_seeds": args.eval_seeds, "eval_split": args.eval_split,
                              "eval_reference": args.eval_reference, "eval_applications": paper1_monitor.APPLICATIONS})

    val_curve, best = [], {"update": None, "validation_loss": math.inf}

    def validate(update):
        judged.eval()
        v = validation_loss(nets, judged, val)
        judged.train()
        val_curve.append({"update": update, "validation_loss": round(v, 6)})
        if v < best["validation_loss"]:
            best.update(update=update, validation_loss=v)
            save_checkpoint(folder / "interaction.pt", judged, settings, update, v)
        print(json.dumps({"update": update, "validation_loss": round(v, 6), "best_update": best["update"]}), flush=True)
        if wb is not None:
            wb.log({"validation_loss": v}, step=update)

    validate(0)                                              # delta is 0 here: the plain sum's own validation loss
    if monitor is not None:
        monitor.evaluate(judged, 0)
    gen = torch.Generator().manual_seed(args.seed)
    losses, begin, rate, adv_curve, presence_log = [], time.time(), None, [], []
    stopped_at = None
    centre_log = []
    if args.patience < 0:
        raise SystemExit("--patience must be 0 or more")
    if args.patience > 0:
        settings.update({"patience": args.patience,
                         "patience_rule": "training stops at a validation reading that comes this many updates or more after the "
                                          "lowest validation loss so far; the kept checkpoint's rule is unchanged"})
        if wb is not None:
            wb.config.update({"patience": args.patience})
    for update in range(1, args.updates + 1):
        idx = torch.randint(len(tr_x), (args.batch,), generator=gen)                 # positives with replacement
        sigma = draw_sigma(args.batch, gen)
        noise = torch.randn((args.batch, 3, 64, 64), generator=gen)
        if high is not None:
            m, lo, hi, hgen = high
            sigma[args.batch - m:] = torch.empty(m).uniform_(lo, hi, generator=hgen).exp()
        if presence is not None:
            loss, _, (p_term, p_owned) = training_loss(nets, model, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV),
                                                       noise.to(DEV), presence=presence)
            presence_log.append((p_term, p_owned))
        elif not adv and centre is not None:
            loss = training_loss(nets, model, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV))
            c_term = ((centre[1](centre[2]["h"]) - centre[3][idx].to(DEV)) ** 2).mean()
            centre_log.append(float(c_term.detach()))
            loss = loss + centre[0] * c_term
            if wb is not None and update % 10 == 0:
                wb.log({"centre_term": float(np.mean(centre_log[-10:]))}, step=update)
        elif not adv and drop is not None:
            hide = torch.rand(args.batch, generator=drop) < args.count_dropout
            told = tr_c[idx].clone()
            told[hide] = 0                                   # both counts of a two-count row at once
            hidden[0] += int(hide.sum())
            hidden[1] += args.batch
            loss = training_loss(nets, model, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV),
                                 delta_count=told.to(DEV))
        elif not adv:
            loss = training_loss(nets, model, tr_x[idx].to(DEV), tr_c[idx].to(DEV), sigma.to(DEV), noise.to(DEV))
        else:
            x0b, cb = tr_x[idx].to(DEV), tr_c[idx].to(DEV)
            loss, d_new = training_loss(nets, model, x0b, cb, sigma.to(DEV), noise.to(DEV), return_d=True)
            g_adv, numbers = adversary.step(update, x0b, cb, d_new)
            denoising = float(loss.detach())
            loss = loss + args.adv_weight * g_adv
            if update % ADV_CURVE_EVERY == 0:
                adv_curve.append([update, round(denoising, 6), *(round(v, 6) for v in numbers)])
                print(json.dumps({"update": update, "denoising_loss": round(denoising, 6), "disc_loss": round(numbers[0], 4),
                                  "disc_real": round(numbers[1], 4), "disc_fake": round(numbers[2], 4),
                                  "adv_term": round(numbers[3], 4)}), flush=True)
                if wb is not None:
                    wb.log({"denoising_loss": denoising, "disc_loss": numbers[0], "disc_real": numbers[1], "disc_fake": numbers[2],
                            "adv_term": numbers[3]}, step=update)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if use_ema:
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - decay)
        losses.append(float(loss.detach()))
        if wb is not None and update % 10 == 0:
            wb.log({"loss": float(np.mean(losses[-10:]))}, step=update)
        if update == pdisc.TIMING_UPDATES:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rate = (time.time() - begin) / update
            pdisc.stop_if_over(folder, {"stage": "methodA-train", "seconds_per_update": round(rate, 5),
                                        "hours_per_1000_updates": round(rate * 1000 / 3600, 4), "updates": args.updates,
                                        "already_gpu_hours": args.already_gpu_hours, "other_gpu_hours": args.other_gpu_hours,
                                        "projected_gpu_hours": pdisc.projection(rate, args.updates, args.already_gpu_hours,
                                                                                args.other_gpu_hours)},
                               stop_override=args.gpu_hours_stop)
        if update % args.val_every == 0 or update == args.updates:
            validate(update)
        stop_now = (args.patience > 0 and val_curve[-1]["update"] == update and best["update"] is not None
                    and update - best["update"] >= args.patience)
        if monitor is not None and (update % args.eval_every == 0 or update == args.updates or stop_now):
            monitor.evaluate(judged, update)
        if stop_now:                                         # --patience: no new lowest validation loss for that many updates
            stopped_at = update
            print(json.dumps({"stopped_early_at": update, "best_update": best["update"], "patience": args.patience}), flush=True)
            break
        if args.save_every > 0 and update % args.save_every == 0:
            save_checkpoint(folder / f"ckpt-{update:06d}.pt", judged, settings, update, val_curve[-1]["validation_loss"]
                            if val_curve[-1]["update"] == update else None)
    seconds = time.time() - begin
    result = {"updates": stopped_at if stopped_at is not None else args.updates, "updates_asked": args.updates,
              "stopped_early_at": stopped_at, "seconds": round(seconds, 1), "seconds_per_update_first_200": rate,
              "loss_curve_every": LOSS_CURVE_EVERY,
              "loss_curve": [round(float(np.mean(losses[i:i + LOSS_CURVE_EVERY])), 6) for i in range(0, len(losses), LOSS_CURVE_EVERY)],
              "validation_curve": val_curve, "validation_loss_plain_sum": val_curve[0]["validation_loss"],
              "best_update": best["update"], "best_validation_loss": round(best["validation_loss"], 6),
              "checkpoint": str(folder / "interaction.pt"), "settings": settings, "device": ps.device_name(),
              "wandb_run": wb.url if wb is not None else None}
    if monitor is not None:
        result["monitor"] = monitor.summary(seconds)
    if drop is not None:
        result.update({"count_hidden_examples": hidden[0], "count_drawn_examples": hidden[1],
                       "count_hidden_share": round(hidden[0] / max(1, hidden[1]), 5)})
    if centre is not None:
        result["centre_curve"] = [round(float(np.mean(centre_log[i:i + LOSS_CURVE_EVERY])), 6)
                                  for i in range(0, len(centre_log), LOSS_CURVE_EVERY)]
        torch.save(centre[1].state_dict(), folder / "centre-head.pt")
    if presence is not None:                                 # the presence term (unweighted) and owned share, per block of updates
        result.update({"presence_curve_columns": ["mean presence term before its weight", "mean share of pixels one expert owns alone"],
                       "presence_curve": [[round(float(np.mean([p for p, _ in presence_log[i:i + LOSS_CURVE_EVERY]])), 6),
                                           round(float(np.mean([o for _, o in presence_log[i:i + LOSS_CURVE_EVERY]])), 5)]
                                          for i in range(0, len(presence_log), LOSS_CURVE_EVERY)]})
    if use_ema:
        save_checkpoint(folder / "interaction-final.pt", ema, settings, args.updates, val_curve[-1]["validation_loss"])
        save_checkpoint(folder / "interaction-final-raw.pt", model, settings, args.updates, None)
        result.update({"final_checkpoint": str(folder / "interaction-final.pt"),
                       "final_raw_checkpoint": str(folder / "interaction-final-raw.pt"),
                       "final_validation_loss": val_curve[-1]["validation_loss"]})
    if adv:
        result.update({"adversarial_curve_columns": ["update", "denoising loss", "disc loss", "disc mean real score",
                                                     "disc mean fake score", "delta's adversarial term"],
                       "adversarial_curve": adv_curve})
    (folder / "train.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("updates", "seconds", "best_update", "best_validation_loss", "validation_loss_plain_sum")}),
          flush=True)
    if wb is not None:
        wb.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------
# sample


@torch.no_grad()
def cmd_sample(args):
    if not args.checkpoint and not args.zero_delta:
        raise SystemExit("give --checkpoint interaction.pt (or --zero-delta for the plain sum through this code)")
    if args.corrector_steps < 0 or args.corrector_size <= 0:
        raise SystemExit("--corrector-steps must be 0 or more and --corrector-size above 0")
    folder = ps.run_dir(args)
    nets, encoder = ps.load_three(args)
    if args.checkpoint:
        model, record = load_interaction(pdisc.resolve(args.root, args.checkpoint))
    else:                                                    # zero-delta with no checkpoint: an untrained delta, multiplied by 0
        model, record = InteractionNet().to(DEV).eval().requires_grad_(False), {"update": None, "width": WIDTH}
    t = ps.sigmas()
    counts = ps.parse_counts(args.counts)
    gated = args.gate_band is not None
    inputs = getattr(model, "inputs", "experts")
    if inputs == "none" and (args.zero_delta or args.delta_scale != 1.0 or gated):
        raise SystemExit("a --delta-inputs none checkpoint is the whole denoiser: no --zero-delta, --delta-scale or --gate-band")
    if gated and args.delta_schedule:
        raise SystemExit("--delta-schedule is not for --gate-band")
    if args.delta_applications < 1 or (gated and args.delta_applications != 1):
        raise SystemExit("--delta-applications must be 1 or more, and 1 under --gate-band")
    if gated and (args.delta_scale != 1.0 or args.delta_count is not None):
        raise SystemExit("--delta-scale and --delta-count are not available under --gate-band")
    if args.delta_count is not None and args.delta_count not in ps.COUNTS:
        raise SystemExit(f"--delta-count must be among {ps.COUNTS}")
    guidance_steps = None
    if args.count_guidance != 1.0:                           # count guidance (see the docstring); nothing here at 1
        if gated or args.delta_count is not None:
            raise SystemExit("--count-guidance is not for --gate-band or --delta-count")
        trained_drop = record.get("settings", {}).get("count_dropout", 0)
        if not trained_drop:
            raise SystemExit("--count-guidance needs a checkpoint trained with --count-dropout above 0")
        guidance_steps = parse_steps(args.count_guidance_steps)
    if gated:
        if args.gate_band < 0:
            raise SystemExit("--gate-band must be 0 or more pixels")
        ps.check_blue_offset(args.blue_dir, 0)
        empty = ps.load_mean_empty(args.mean_empty)
        gate_share = []
    pictures, begin = 0, time.time()
    for k in counts:
        for batch in ps.batches(ps.seeds_for(args, k), args.batch):
            x, _ = ps.starting_noise(batch)
            if gated:
                m_r, m_b, gate = gate_masks(args, k, batch, empty)
                gate_share += gate.flatten(1).mean(1).tolist()
                denoise = gated_denoiser(nets, model, k, len(batch), m_r, m_b, gate, zero_delta=args.zero_delta)
            elif (args.delta_applications != 1 or args.delta_scale != 1.0 or args.delta_count is not None or args.delta_schedule
                  or args.count_guidance != 1.0):
                denoise = interaction_denoiser(nets, model, k, len(batch), zero_delta=args.zero_delta,
                                               applications=args.delta_applications, delta_scale=args.delta_scale,
                                               delta_k=args.delta_count, schedule=parse_schedule(args.delta_schedule),
                                               guidance=args.count_guidance, guidance_steps=guidance_steps)
            else:
                denoise = interaction_denoiser(nets, model, k, len(batch), zero_delta=args.zero_delta)
            if args.save_step_predictions:                   # wraps the denoiser only to keep each step's first evaluation
                preds, inner = {}, denoise

                def denoise(x, s, step, second=False, inner=inner, preds=preds):
                    d = inner(x, s, step, second)
                    if not second:
                        preds[step] = ps.to_uint8(encoder, d)
                    return d
            hook = corrector(denoise, batch, args.corrector_steps, args.corrector_size) if args.corrector_steps > 0 else None
            x = ps.heun(denoise, x, t, after_step=hook)
            ps.save(ps.to_uint8(encoder, x), folder / f"count-{k}", batch)
            if args.save_step_predictions:
                for step, images in preds.items():
                    ps.save(images, folder / "steps" / f"step-{step:02d}" / f"count-{k}", batch)
            pictures += len(batch)
    seconds = time.time() - begin
    ps.log_json(folder, "timing", {"stage": "methodA-sample", "zero_delta": bool(args.zero_delta), "checkpoint": args.checkpoint,
                                   "checkpoint_update": record.get("update"), "width": record.get("width"), "counts": counts,
                                   "corrector_steps": args.corrector_steps,
                                   **({"step_predictions": "steps/step-<ii>/count-<k>/<seed>.png: D at each step's first evaluation"}
                                      if args.save_step_predictions else {}),
                                   **({"delta_applications": args.delta_applications,
                                       "delta_repeat_rule": "each further pass reads D_red + c/2, D_blue + c/2, D_empty, c the "
                                                            "correction so far"} if args.delta_applications != 1 else {}),
                                   **({"delta_scale": args.delta_scale} if args.delta_scale != 1.0 else {}),
                                   **({"delta_inputs": inputs, "delta_inputs_rule": (
                                       "the checkpoint reads the plain sum as one picture; its output is added to the plain sum"
                                       if inputs == "sum" else "the checkpoint is the whole denoiser, c_skip x + c_out F; no expert "
                                       "is called and it is computed once per evaluation whatever --delta-applications says")}
                                      if inputs != "experts" else {}),
                                   **({"delta_schedule": args.delta_schedule} if args.delta_schedule else {}),
                                   **({"count_guidance": args.count_guidance, "count_guidance_steps": args.count_guidance_steps,
                                       "count_guidance_rule": "on those sampler steps every delta application is delta(no count) + "
                                                              "W (delta(counts) - delta(no count)), no count = count 0"}
                                      if args.count_guidance != 1.0 else {}),
                                   **({"checkpoint_count_dropout": record["settings"]["count_dropout"]}
                                      if record.get("settings", {}).get("count_dropout") else {}),
                                   **({"delta_count": args.delta_count, "delta_count_rule": "delta told this count; both experts "
                                       "told the asked count k"} if args.delta_count is not None else {}),
                                   "corrector_size": args.corrector_size if args.corrector_steps > 0 else None,
                                   "corrector_noise": (f"one CPU generator per seed, seeded {CORRECTOR_SEED_OFFSET} + seed"
                                                       if args.corrector_steps > 0 else None),
                                   "denoiser_calls_per_picture": 2 * ps.STEPS - 1 + (ps.STEPS - 1) * args.corrector_steps,
                                   "seed_choice": {"seeds": args.seeds, "split": args.split, "set": args.set, "side": args.side,
                                                   "limit": args.limit},
                                   **({"gate_band": args.gate_band, "gate_overlap": args.gate_overlap, "red_dir": args.red_dir,
                                       "blue_dir": args.blue_dir, "mean_empty": args.mean_empty,
                                       "gate_share_median": round(float(np.median(gate_share)), 5),
                                       "seeds_with_empty_gate": sum(g == 0 for g in gate_share)} if gated else {}),
                                   "pictures": pictures, "seconds": round(seconds, 1),
                                   "seconds_per_picture": round(seconds / max(1, pictures), 4), "device": ps.device_name()})


# ---------------------------------------------------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    def common(p, batch):
        p.add_argument("--run", required=True, help="the run name; outputs go to <root>/<run>/")
        p.add_argument("--root", default=str(ps.PAPER1_ROOT), help="where runs write (default %(default)s)")
        p.add_argument("--red-net", default=str(ps.RED_NET))
        p.add_argument("--blue-net", default=str(ps.BLUE_NET))
        p.add_argument("--empty-net", default=str(ps.EMPTY_NET))
        p.add_argument("--edm2", default=str(ps.EDM2_DIR), help="EDM2 checkout, for its pickles and seeding")
        p.add_argument("--batch", type=int, default=batch)
        return p

    p = common(sub.add_parser("train"), BATCH)
    p.add_argument("--positives", required=True, help="a pack folder of real joint scenes, holding count-<k>/<index:06d>.png")
    p.add_argument("--updates", type=int, default=UPDATES)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--seed", type=int, default=0, help="the random start and the order of examples")
    p.add_argument("--width", type=int, default=WIDTH, help="delta's base width (default %(default)s: 2,968,739 weights)")
    p.add_argument("--val-every", type=int, default=VAL_EVERY, help="updates between validation readings (default %(default)s)")
    p.add_argument("--already-gpu-hours", type=float, default=0.0, help="GPU-hours already spent, counted toward the stop")
    p.add_argument("--other-gpu-hours", type=float, default=0.0, help="GPU-hours still to come after training, counted toward the stop")
    p.add_argument("--gpu-hours-stop", type=float, default=None,
                   help="replace the first result's 4 GPU-hour cost stop for this run (a spend decision, recorded in projection)")
    p.add_argument("--no-wandb", dest="wandb", action="store_false", help="do not log to W&B")
    p.add_argument("--wandb-title", default=None,
                   help="the W&B run's display name, in plain English (default: the run folder's code name); the code name is "
                        "then kept in the run's config as code_name and as the tag code:<run>")
    p.add_argument("--wandb-notes", default=None, help="the W&B run's notes: what it changes, why, and the bar (default: none)")
    p.add_argument("--wandb-tags", default=None, help="comma-separated W&B tags (default: none)")
    p.add_argument("--wandb-group", default=None, help="the W&B group, such as \"count fixes\" (default: none)")
    p.add_argument("--centre-weight", type=float, default=0.0,
                   help="P1-n: weight of an auxiliary head predicting each colour's object-centre map from delta's last 64 by 64 block "
                        "(default 0: Method A exactly, no head built)")
    p.add_argument("--centre-maps", default=str(CENTRE_MAPS), help="the centre maps file for --centre-weight")
    p.add_argument("--patience", type=int, default=0,
                   help="stop once this many updates pass with no new lowest validation loss (0, the default: train every update); "
                        "the kept checkpoint's rule is unchanged")
    p.add_argument("--eval-every", type=int, default=1000 if os.environ.get("TRAIN_MONITOR") == "1" else 0,
                   help="every N updates (and at 0 and the last) sample the judged weights, twice-applied, on fixed tuning touching "
                        "seeds and log the count read, a grid and a per-picture table (paper1_monitor.py); 0 (the default) is off; "
                        "a launch script that sets TRAIN_MONITOR=1 makes it 1000")
    p.add_argument("--eval-seeds", type=int, default=48, help="tuning touching seeds per evaluation, the same number per count")
    p.add_argument("--eval-split", default=str(ps.PAPER1_ROOT / "paper1-first-lone-red" / "split.json"))
    p.add_argument("--eval-reference", default=str(ps.PAPER1_ROOT / "paper1-methodA-joint4-w192-u48k" / "interaction.pt"),
                   help="the candidate checkpoint read once on the same seeds as a reference line ('none' to skip)")
    p.add_argument("--adv-weight", type=float, default=0.0,
                   help="the adversarial term's weight (default 0: Method A exactly, no discriminator built); see the docstring")
    p.add_argument("--adv-r1-head-only", action="store_true",
                   help="R1 with the expert features detached, through the discriminator's pixel path only (default: through the experts)")
    p.add_argument("--adv-experts", type=int, default=3, choices=(2, 3),
                   help="experts the discriminator reads: 3 red, blue and empty (default), 2 red and blue")
    p.add_argument("--presence-weight", type=float, default=0.0,
                   help="the object-presence term's weight (default 0: Method A exactly, nothing extra computed); see the docstring")
    p.add_argument("--high-noise-share", type=float, default=0.0,
                   help="share of each batch's sigmas drawn log-uniform on --high-noise-band (default 0: Method A exactly)")
    p.add_argument("--high-noise-band", default="4.5,80", help="lo,hi of the high-noise band (default %(default)s)")
    p.add_argument("--ema-decay", type=float, default=0.0,
                   help="average delta's weights at this decay and judge the average (default 0: off; the toy's 0.999)")
    p.add_argument("--save-every", type=int, default=0,
                   help="write the judged weights as ckpt-<update>.pt every this many updates (default 0: off)")
    p.add_argument("--attention16", action="store_true",
                   help="add a 16 by 16 self-attention block after delta's 32 by 32 blocks (default: off, Method A exactly)")
    p.add_argument("--two-count", action="store_true",
                   help="delta told red's and blue's counts separately; positives may hold count-<r>-<b>/ (default: off, Method A exactly)")
    p.add_argument("--count-dropout", type=float, default=0.0,
                   help="P1-w: with this probability per example delta is told no count (count 0, an all-zero one-hot; both counts "
                        "under --two-count) while the experts keep the true counts (default 0: off, Method A exactly)")
    p.add_argument("--delta-inputs", choices=DELTA_INPUTS, default="experts",
                   help="P1-z: what delta reads. experts (the default): Method A exactly. sum: the plain sum as one picture in place "
                        "of the three expert guesses, output added to the plain sum. none: no expert at all, the network is the whole "
                        "denoiser (c_skip x + c_out F) and the experts are never called. See the docstring")
    p.add_argument("--presence-mean-empty", default=str(ps.PAPER1_ROOT / "paper1-first-lone-red" / "mean-empty.pt"),
                   help="the mean empty scene the presence term's masks are read against (default %(default)s)")

    p = common(sub.add_parser("sample"), ps.BATCH)
    p.add_argument("--checkpoint", help="interaction.pt from train")
    p.add_argument("--zero-delta", action="store_true", help="multiply delta by 0: the plain sum through this code (the control)")
    p.add_argument("--counts", default="1,2,3")
    p.add_argument("--seeds", help="seed ranges such as 20000-20255; or choose them from a split file below")
    p.add_argument("--split", help="split.json from paper1_sample.py split")
    p.add_argument("--set", choices=ps.SEED_SETS)
    p.add_argument("--side", choices=["touching", "apart"], default="touching")
    p.add_argument("--limit", type=int, help="the first N seeds in seed order, per count")
    p.add_argument("--corrector-steps", type=int, default=0,
                   help="Langevin corrector steps after each Heun step above sigma 0 (default 0: no corrector)")
    p.add_argument("--corrector-size", type=float, default=CORRECTOR_SIZE,
                   help="corrector step as a fraction of sigma squared (default %(default)s)")
    p.add_argument("--delta-applications", type=int, default=1,
                   help="apply delta this many times per evaluation, each on the corrected prediction (default 1: Method A as "
                        "trained); see interaction_denoiser")
    p.add_argument("--delta-schedule", default=None,
                   help="delta applications per sampler step as 'first-last:times,...', e.g. '0-15:3,16-31:1'; steps not named "
                        "use --delta-applications (default: none, the same number at every step)")
    p.add_argument("--delta-scale", type=float, default=1.0,
                   help="multiply delta by this at every application (default 1: Method A as trained; 0 is the plain sum)")
    p.add_argument("--delta-count", type=int, default=None,
                   help="tell a one-count delta this count while both experts are told the asked count (default: the asked count)")
    p.add_argument("--count-guidance", type=float, default=1.0,
                   help="P1-w: on --count-guidance-steps, delta(no count) + W (delta(counts) - delta(no count)) at every application "
                        "(default 1: off, no extra call); needs a checkpoint trained with --count-dropout")
    p.add_argument("--count-guidance-steps", default=COUNT_GUIDANCE_STEPS,
                   help="sampler steps (0 to 31) where count guidance acts, as 'first-last[,first-last]' (default %(default)s: where "
                        "counts become readable and settle, dial probe D3)")
    p.add_argument("--save-step-predictions", action="store_true",
                   help="also write each Heun step's clean-image prediction to <run>/steps/step-<ii>/count-<k>/ (default: off)")
    p.add_argument("--gate-band", type=int, default=None,
                   help="contact-gated Method A: delta only inside the overlap of the two lone samples' dilated object masks, grown "
                        "by this many pixels, and the region sampler elsewhere (default: off, Method A everywhere)")
    p.add_argument("--gate-overlap", choices=("lower", "both"), default="lower",
                   help="the region sampler's overlap rule outside the gate (default %(default)s: the lower object owns the overlap, "
                        "as the lower-on-top paste row)")
    p.add_argument("--red-dir", default=str(ps.PAPER1_ROOT / "paper1-first-lone-red"), help="the red lone run, for the gate's masks")
    p.add_argument("--blue-dir", default=str(ps.PAPER1_ROOT / "paper1-first-lone-blue"))
    p.add_argument("--mean-empty", default=str(ps.PAPER1_ROOT / "paper1-first-lone-red" / "mean-empty.pt"))
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"train": cmd_train, "sample": cmd_sample}[args.stage](args)


if __name__ == "__main__":
    main()
