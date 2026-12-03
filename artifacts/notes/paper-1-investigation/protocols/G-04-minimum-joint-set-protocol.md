# EXP-G-04: the minimum joint set protocol

This protocol fixes, before any training, what the paper's joint-data efficiency number is computed against: the target T, the
metric M, the subsets each method trains on, the training budget, the checkpoint rule, and how much contact supervision each subset
holds. It follows register row EXP-G-04 (master register draft, commit 85829943) word for word; the row's fields are copied verbatim
into `protocol.json`. The experiments that use it are EXP-G-05 to EXP-G-09.

## Words this uses

- **pack**: `paper1-pack-joint4-touching/s1`, the 7,274 joint scenes (64 by 64 pictures) every correction and the joint rival were
  trained from: 775 at one object per colour, 2,590 at two, 3,909 at three.
- **training part**: the 6,546 pack scenes left after `paper1_interaction.split_scenes` holds out every tenth scene; the other 728 are
  the held-out part.
- **subset d<draw>-n<size>**: the scenes one training run is handed, for example `d1-n200` is 200 scenes from draw 1.
- **contact pair**: a red object and a blue object in the same scene whose 64-pixel masks come within 1 pixel of each other.

## The files

| File | What it is |
|---|---|
| `/datasets/mmolefe/poe_repair_min/paper1/paper1-exp-g04-protocol/protocol.json` | the machine-readable protocol; SHA-256 `1725fe98ba92df02eedc6f851b8787d384f5aa73c8f27184c907c204081829b0` |
| `/datasets/mmolefe/poe_repair_min/paper1/paper1-exp-g04-protocol/contact-census.json` | the census below; SHA-256 `149b8d7dff2aada244ef1e53c4371d2fff58d7a54ec419867b52eca91e0b4c36` |
| `/datasets/mmolefe/poe_repair_min/paper1/paper1-g04-subsets/subsets.json` | every subset's scene ids (pack name, render set, render index) with draw seed; SHA-256 `632bd5201a5c194bba806cac955b6b4912bcb41e03d773d5f69dd7d34fc9dba8` |
| `/datasets/mmolefe/poe_repair_min/paper1/paper1-g04-subsets/d<draw>-n<size>.txt` | one pack name per line, the list a training run is handed |
| `/datasets/mmolefe/poe_repair_min/paper1/paper1-g04-subsets/validation-300.txt` | the fixed validation scenes |
| `2-classifier-guidance/scripts/paper1/investigation/g04_minimum_joint_set.py` | the code that drew all of the above; rerunning it rewrites the same files byte for byte |

## Target T

Fixed now, before any curve exists:

- **T_main = 0.9 × M(joint model from scratch at the full 6,546 training scenes)** on the 626 touching evaluation cases, single try.
- **T_low = 0.75 × the same M.**

The number M(joint model from scratch at 6,546) is read once, from a joint model trained from scratch on the whole training part
under the budget rule below. No earlier joint run supplies it, because none was trained under this rule.

## Metric M

**M = the share of cases with both counts right (learned counter) and red meeting blue (pixel rule), single try, no repair, no best
of N.**

- Learned counter: `paper1-p1ai-counter/counter.pt`, read through `paper1_best_sampler.LearnedCounter.counts`; both counts right
  means the red count and the blue count both equal the asked count k.
- Pixel rule: `paper1_sample.contact`, some red pixel within 1 pixel (3 by 3) of some blue pixel, red and blue from
  `paper1_sample.colour_masks` against `paper1-first-lone-red/mean-empty.pt`.
- Secondary, reported separately: the counts-only curve and the contact-only curve (LIT-044 and LIT-066 predict counts fall first).
- Cases: the 626 touching evaluation seeds of `paper1-first-lone-red/split.json`. Development reads on the 384 tuning cases and the
  626; confirmation on the sealed set, at T_main only.

## N* and the efficiency ratio

- N*(T) is read from a monotone (isotonic) fit of M against log N, per draw, interpolated.
- eta(T) = N*_joint(T) / N*_correction(T), for the strongest of the three joint baselines in EXP-G-05 (from scratch, expert copy
  with the label widened, pooled-pretrained).
- Statistics: bootstrap over subset draws for N* and eta; draw ranges reported; a ratio whose interval includes 1 is not a claim.

## Budget and checkpoint rule

The same for every method and every size:

| Setting | Value |
|---|---|
| corrections | up to 16,000 updates |
| joint models | up to 2 million images |
| checkpoint | every 250 updates |
| kept checkpoint | the lowest validation loss on `validation-300.txt` |
| training seeds | one per draw, plus the variance block (EXP-G-05) at 200 scenes |

## Subsets

**Where they come from.** Independent joint scenes of the training part only. The split rule was restated in the script and checked
against `paper1-joint-rival/pack.json`: it reproduces the same 728 held-out names and the same 6,546 training scenes. No two pack
pictures are identical (0 groups with more than one file), so every training scene is its own independent scene and no augmented
copy exists to exclude. Every pack picture was checked byte for byte against the source pack it was copied from, which proves the
file-number mapping to render sets below.

| Pack file number | Render set | Render index |
|---|---|---|
| 000000 to 099999 | `paper1-render-joint2` | the number |
| 100000 to 199999 | `paper1-first-render-joint` | number minus 100,000 |
| 200000 to 299999 | `paper1-render-joint3` | number minus 200,000 |
| 400000 to 499999 | `paper1-render-joint4` | number minus 400,000 |

**How they are drawn.** Draw d (seed d) is one fixed random order of each count's training scenes: `numpy.random.default_rng(d)
.permutation` over that count's scenes sorted by name. A subset of N scenes takes, per count, the first n_k scenes of that order,
with n_k keeping the pack's count shares (`paper1_subset_pack.shares` over 775, 2,590, 3,909). So within a draw, 50 sits inside 100
inside 200 inside 500, inside 1,000 for draws 0 and 1 (checked). Draws are independent; scenes they share by chance: 0 at 50, at most
1 at 100, 3 to 5 at 200, 24 to 36 at 500, 135 at 1,000.

| Size | Draws (seeds) | Scenes per count (1, 2, 3 objects per colour) |
|---|---|---|
| 50 | 0, 1, 2 | 5, 18, 27 |
| 100 | 0, 1, 2 | 11, 35, 54 |
| 200 | 0, 1, 2 | 21, 71, 108 |
| 500 | 0, 1, 2 | 53, 178, 269 |
| 1,000 | 0, 1 | 107, 356, 537 |

**Validation.** A fixed 300 of the 728 held-out scenes (32, 107, 161 per count), drawn with `default_rng(20261203)`; in no subset
(checked).

**The 50-scene subsets in full** (pack names, `c<k>/<number>` for `count-<k>/<number>.png`; every other list is in its `.txt` file):

- d0-n50: c1/000567, c1/200456, c1/203354, c1/400921, c1/402175, c2/000271, c2/000376, c2/000379, c2/000595, c2/001180, c2/001423,
  c2/001903, c2/200958, c2/201678, c2/203760, c2/205245, c2/400169, c2/400412, c2/400994, c2/401270, c2/403421, c2/403904,
  c2/403949, c3/000011, c3/000323, c3/000698, c3/000815, c3/000974, c3/002000, c3/002303, c3/002360, c3/002399, c3/002636,
  c3/200134, c3/201679, c3/201967, c3/202660, c3/203074, c3/204403, c3/204769, c3/400203, c3/401682, c3/402054, c3/402696,
  c3/403239, c3/403554, c3/403587, c3/404271, c3/405201, c3/405381
- d1-n50: c1/001044, c1/200471, c1/200741, c1/201662, c1/401824, c2/000469, c2/000922, c2/001363, c2/001519, c2/001552, c2/001690,
  c2/001810, c2/001885, c2/100097, c2/200046, c2/200160, c2/201909, c2/202260, c2/202566, c2/402356, c2/402515, c2/404618,
  c2/404744, c3/001256, c3/002330, c3/002513, c3/002690, c3/200080, c3/200386, c3/200770, c3/201472, c3/201883, c3/202138,
  c3/202579, c3/202996, c3/204418, c3/205144, c3/400425, c3/401160, c3/401763, c3/402216, c3/402861, c3/402897, c3/402993,
  c3/403875, c3/404496, c3/404919, c3/405108, c3/405264, c3/405279
- d2-n50: c1/201071, c1/205088, c1/400861, c1/401527, c1/401842, c2/000580, c2/001546, c2/001648, c2/001735, c2/002071, c2/200022,
  c2/200793, c2/201882, c2/202419, c2/202524, c2/203178, c2/204996, c2/205014, c2/401105, c2/401321, c2/403295, c2/403868,
  c2/405026, c3/000044, c3/000152, c3/001172, c3/001751, c3/200305, c3/200728, c3/201964, c3/202117, c3/202240, c3/202345,
  c3/202546, c3/202630, c3/203056, c3/203356, c3/203875, c3/204094, c3/204316, c3/204646, c3/205078, c3/400155, c3/400239,
  c3/400647, c3/400806, c3/401016, c3/401496, c3/403887, c3/404220

## The contact census

Read from the renders' own per-object masks at 64 pixels (an object pixel is one the object covers at least half of), one contact
pair per red and blue object within 1 pixel (`paper1_pack.near`). **Scene contact rate** is the share of scenes with at least one
contact pair. **Pair contact rate** is contact pairs over all red-blue pairs (k × k per scene). **N_contact** is the number of contact
pairs. Pairs in one scene are not independent (AUD-003), so the scene count is the unit of supervision and N_contact is reported
beside it, never in place of it.

Every pack scene has at least one contact pair (0 of 7,274 fail the pack's touching rule), so the scene contact rate is 1.0 for every
subset by construction: the pack holds touching scenes only. What varies is how many pairs touch.

| Set | Scenes | Red-blue pairs | N_contact | Pair contact rate | Contact pairs per scene |
|---|---:|---:|---:|---:|---:|
| training part | 6,546 | 41,717 | 10,360 | 0.248 | 1.58 |
| validation-300 | 300 | 1,909 | 459 | 0.240 | 1.53 |
| d0-n50 | 50 | 320 | 80 | 0.250 | 1.60 |
| d1-n50 | 50 | 320 | 75 | 0.234 | 1.50 |
| d2-n50 | 50 | 320 | 75 | 0.234 | 1.50 |
| d0-n100 | 100 | 637 | 162 | 0.254 | 1.62 |
| d1-n100 | 100 | 637 | 150 | 0.236 | 1.50 |
| d2-n100 | 100 | 637 | 155 | 0.243 | 1.55 |
| d0-n200 | 200 | 1,277 | 319 | 0.250 | 1.60 |
| d1-n200 | 200 | 1,277 | 314 | 0.246 | 1.57 |
| d2-n200 | 200 | 1,277 | 328 | 0.257 | 1.64 |
| d0-n500 | 500 | 3,186 | 797 | 0.250 | 1.59 |
| d1-n500 | 500 | 3,186 | 793 | 0.249 | 1.59 |
| d2-n500 | 500 | 3,186 | 827 | 0.260 | 1.65 |
| d0-n1000 | 1,000 | 6,364 | 1,568 | 0.246 | 1.57 |
| d1-n1000 | 1,000 | 6,364 | 1,583 | 0.249 | 1.58 |

By count, over the training part: one object per colour 699 scenes, every pair touching (pair contact rate 1.0); two objects 2,321
scenes, 2,984 contact pairs of 9,284 (0.321); three objects 3,526 scenes, 6,677 of 31,734 (0.210). Each subset's per-count numbers
and the histogram of contact pairs per scene are in `contact-census.json`.

## What this protocol leaves open

- The 626 is overused; the ratio is confirmed on the sealed set only at T_main (the row's remaining confound).
- The value of T exists only after the from-scratch joint model at 6,546 scenes is trained under this budget rule.
