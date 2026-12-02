# Paper 1 in five minutes

**What it does.** Two image models are trained apart, one on scenes of red objects only and one on blue only (EDM2,
64 by 64, CLEVR-style renders), plus a model of the empty floor. Adding their predictions (the standard product of
experts) fails where a red and a blue object touch: both models claim the same pixels and the picture shows a dark
purple blend. Paper 1 keeps the three models frozen and trains a small correction network (about 9.9 million
weights) on 7,274 rendered scenes where red and blue touch. It reads each model's guess and the noisy picture, and
adds what the sum misses. The best version also trains a head that predicts object centres, and repairs the layout
once mid-sampling (step 14 of 32).

<a href="figures/findings-same-cases-every-version.png"><img src="figures/findings-same-cases-every-version.png" width="560" alt="Eight versions on the same 12 test cases with blind calls under each tile."></a>

**What it found** (626 test cases where a red must touch a blue; blind counts by reviewers who never see which method
drew a picture; second reviewers agree on 0.95 to 0.985; source `artifacts/notes/progress/setup/supervisor.md`):

| Version | Both counts right | Red meets blue | Compute |
|---|---:|---:|---:|
| plain sum | every picture a purple blend | 0 | 1x |
| Method A (correction only) | 354 | | 1x |
| best version, 1 try (centre head + layout repair) | 442 | 562 | 1.06x |
| best version, best of 4 tries | 514 | 569 | 4.2x |
| Method A, best of 4 tries | 474 | 578 | 4x |
| one joint model trained on the same 7,274 scenes, same repair | 407 | 511 | unknown |

- It beats the joint model trained on the same scenes, on counts (p 0.009) and contact (p 0.000002).
- At equal compute it beats Method A (514 against 474, p 0.0017); Method A with 4 tries beats the 1-try best version,
  so compute is reported beside every count.
- Reading each expert separately matters: the same network without the experts gets 161 both-right, with only
  their sum 230, Method A 266 (automatic counter).
- The contact rule transfers to count pairs never trained on (0.946 of full training); counting does not (0 of 256
  at 3 and 3).

**Where it fails.** Counts at 3 objects (142 of 256 right for the best 1-try version); dropped and merged objects;
faint ghost specks; 64 of 626 pairs drift apart; strict occlusion and shadows not yet measured; one synthetic
64 by 64 world only. Langevin correctors, guidance, count steering and a centre-steering dial all failed their bars.

**Against DCFM (Morshed and Boddeti, ICML 2026): a neighbour, not an extension or a fix.** DCFM composes attributes
of one object (a digit and its colour) from separate data silos, sees no example of the combination it is tested
on, retrains its experts after exchanging them, and pushes the interaction to zero with an independence penalty.
Paper 1 composes separate objects that touch, trains on joint examples, keeps its experts frozen, and learns the
interaction. They meet only at the wider plan's Colored MNIST step (not started), where DCFM-A's printed novel FID is
11.41. DCFM's code is not public.

**Compared now** (run on our 626 cases): the plain-sum rule of Composable Diffusion (0 meet), SuperDiff (0 meet),
Reduce-Reuse-Recycle-style Langevin correctors (nulls), Diffusion-DPO used as a fine-tune (376), the joint model,
the paste, Method A best of N. **Not yet compared:** DCFM, CoInD, Logical Guidance (no CLEVR), Bradley et al.,
Feynman-Kac correctors (training-free, could run now).

**Next.** Results from eight running experiments by 4 December (global branch, mask and depth loss, boundary loss,
cross-attention, count loss, slots with centre head, two more seeds, longer training). Then the wider plan: Colored
MNIST against DCFM, two-digit MNIST, squares with circles, chest X-ray (cardiomegaly with effusion) against a model
trained on real joint films. Other interactions (occlusion, shadow, colour, overlap) as separate experiments.
Paper 2 does identity on SDXL; Paper 3 takes clinical validity of composed X-rays.

**The one thing to ask the supervisor:** is "beats a joint model trained on the same joint data, with frozen
separate experts" the headline claim, or should the paper lead with transfer (the contact rule carrying to unseen
counts), which is closer to DCFM's question?

Full briefing: [the README](README.md). Questions and answers: [the likely questions](likely-questions.md).
