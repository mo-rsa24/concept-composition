# Composing two chest X-ray experts so one finding does not hide another: the plain summary

A self-contained summary for discussing the X-ray version of Paper 1 with other people or assistants. It carries
the lessons of Paper 1 (composing two separately trained image models on synthetic CLEVR scenes) into chest X-rays.
Paper 1's numbers were measured on 64 by 64 synthetic scenes of coloured shapes; on X-rays they are hypotheses to
test, not results. X-ray counts come from the NIH ChestX-ray14 label file and VinDr-CXR's `train.csv`, counted on
2026-11-18; literature claims come from three literature reports the project holds. Numbers marked "stated" are
reported by a paper or an earlier project and have not been re-run here.

## Words this uses

| Word | Meaning here |
|---|---|
| Finding | something a radiologist can see on the film: a nodule, a mass, fluid (pleural effusion), an opacity, consolidation, a big heart (cardiomegaly) |
| Disease | a diagnosis; some show as a pattern of findings (tuberculosis), some show nothing on the film (HIV) |
| Expert | a generator that draws films with one finding; here a small adapter (LoRA) on RoentGen-v2, a chest X-ray version of Stable Diffusion |
| Composition | drawing one film from two experts at once by adding their predictions at every sampling step, minus a "no finding" prediction |
| Correction | a small network trained to add what plain composition misses (Paper 1's "Method A") |
| Joint films | real films that show both findings of a pair |
| Blind count | a reader counts findings on shuffled, unlabelled pictures without knowing which method drew them |

## The problem

**A nodule or mass goes missing when a second finding is in the film.** Radiologists miss nodules and masses
more than any other finding, and an obvious second finding lowers nodule detection (called satisfaction of search;
Samuel, Kundel et al. 1995; Kim and Mansfield 2014 report it behind 22 percent of delayed diagnoses). Tuberculosis
is the benign disease most often confused with lung cancer, or hiding it (Kim 1999: 14 of 16 cancers misread as a
combined disease were called tuberculosis). Eight generator papers say a model asked for two findings draws only
one ("one characteristic often dominates"), and two say the cause is an independence assumption that drops the
interaction between the findings.

**The goal:** draw realistic films where a nodule sits beside a second finding, in particular beside tuberculosis,
where no dataset holds both, to test and train nodule detectors on exactly the films where people and models miss
nodules.

## Why composition, and where it is not needed

- **Not needed to show the problem:** real films already show it (step 3 measures it with no generator).
- **Not needed where joint films exist:** NIH holds 1,931 films with a nodule or mass and effusion; a model trained
  on them learns the pair directly, and an earlier project found pasting beat composition downstream there
  (AUC 0.600 against 0.535, stated).
- **Needed where no dataset holds both findings:** NIH has no tuberculosis label, and the tuberculosis set held has
  no nodule label, so nodule with tuberculosis can only be drawn by combining two experts.
- **Needed where the base model cannot draw a finding:** RoentGen-v2 was trained on 66,760 films from one Boston
  hospital (MIMIC-CXR), so it has probably seen little tuberculosis (an inference, checked in step 4).

## What Paper 1 found, in one paragraph each

Paper 1 composes two image models trained apart (one draws only red objects, one only blue) and trains a small
correction network that reads both models' outputs and adds what their plain sum misses. All numbers below are on
626 test scenes where a red and a blue object touch, counted blind by reviewers unless marked.

1. **Plain composition fails where the two claim the same pixels.** Where objects touch, the plain sum draws a
   purple blend; a learned correction fixes contact (572 of 626 right against 517 for pasting and 522 for one
   model trained on the same joint scenes; automatic read).
2. **Whether composition works depends on the experts' training data.** Experts trained only on a single centred
   object blend into one shape every time, even when asked for separate objects, because nothing in their data
   says another object may share the frame.
3. **Reading each expert matters.** The same correction network given only the noisy picture (a small joint model)
   gets both counts and contact right on 161 of 626 against 266 for the correction that reads the experts
   (automatic read).
4. **Counting is the hard part, and composition itself loses objects.** On 178 of 626 cases both experts alone drew
   the right count but the composed picture dropped or added one.
5. **What fixes counts is an explicit object-level step, not a nudge.** Blind counts, both colours right: plain
   correction 354; layout repair 405 (mid-sampling, count each colour on a quick preview, paste a missing object
   into free space, keep sampling); a correction trained with an object-centre head 401 (it also learns where each
   object is); preference training on count-right pictures 376. All three beat the plain correction on the same
   cases (paired test, p 0.00006, 0.0006, 0.012). Classifier and discriminator guidance, Langevin correctors,
   activation steering and extra correction passes changed counts by 10 or less.
6. **The contact rule transfers; counting does not.** A correction trained only on scenes with 1 red and 1 blue
   object kept 0.95 of full training's contact on count pairs it never saw, but got counts right on 0 of 256 at
   3 red and 3 blue.
7. **Automatic checkers mislead.** The automatic counter disagreed with blind reviewers on every method, under-read
   the base method (299 against 354 blind) and inflated gaps between methods; a fix selected by the same checker
   that scores it looks better than it is.
8. **Making each expert better at its own job does not carry over automatically.** Count adapters raised the
   experts' own counting from 411 to 527 of 626 but added only 13 to 18 of 384 inside the composition, and
   retraining the correction on the adapted experts made counts worse.

## The X-ray version of the method

| Paper 1 | X-ray version |
|---|---|
| red expert, trained on red objects only | tuberculosis expert: a LoRA on RoentGen-v2 trained on the held tuberculosis set (1,745 TB and 514 normal films) |
| blue expert, trained on blue objects only | nodule expert: RoentGen-v2's own "nodule" prompt, or a LoRA on nodule films (NIH, NODE21) |
| empty-scene model, subtracted | the "no finding" prediction of the same adapter, subtracted, so the tuberculosis set's own hospital and scanner look cancels |
| learned correction on 7,274 joint scenes | a correction trained on X-ray pairs that do have joint films (nodule with effusion: 1,931 NIH films; nodule with consolidation: 911; nodule with cardiomegaly: 192) and applied to nodule with tuberculosis |
| object-centre head | a nodule-location head on the correction, supervised by nodule boxes (VinDr-CXR's radiologist boxes; NODE21's 1,134 films with nodule boxes) |
| layout repair | mid-sampling, a nodule detector reads a quick preview; if the nodule is missing, a real nodule patch is placed where nodules occur and sampling continues; no joint films needed |
| blind count by reviewers | blind count by a radiologist or trained reader, before any checker's call |

**The one catch.** The correction needs joint films to train, and nodule with tuberculosis has none. Paper 1 says a
correction carries a local rule (who owns overlapping pixels) to settings it never saw, but not the presence of an
object (finding 6). Keeping the nodule present must therefore come from an explicit step (the location head,
trained on pairs with boxes, and layout repair, which needs no joint films), with transfer of the correction tested
as a hypothesis.

**What is dropped from the earlier X-ray plan.** The "early push" (a classifier judging the pair nudges the first
sampling steps) is demoted: on synthetic scenes and on animals it made two bodies without the right identities,
added nothing on top of a stronger training-free method, and its pictures were not reproducible.

## Are we composing the right findings and diseases?

**The rules a pair must pass.**

1. Both are visible on the film (a finding, or a disease through its visible pattern; HIV is out).
2. The labels do not nest (VinDr's "lung opacity" includes fibrosis and nodules, so "opacity with fibrosis" is often
   one lesion labelled twice).
3. Each has its own training films, labelled, from data we hold.
4. The clinical question is real: radiologists or detectors are known to miss one beside the other.
5. Composition has a job: no dataset holds both, or the base model cannot draw one.
6. There is a real test set with both, so the result can be checked on real films.

**The pairs, against those rules.**

| Nodule or mass with | Role | Joint films we hold | Our concern |
|---|---|---|---|
| tuberculosis | the composition pair | none (NIH has no TB label; the TB set has no nodule label); VinDr's PhysioNet labels add TB (479 training, 164 test films) and lung tumour (132, 80), not yet held | **tuberculosis can itself show as nodules** (tuberculomas, nodular infiltrates) and cavities, so "nodule with tuberculosis" may partly nest, the same trap as opacity with fibrosis; the TB set may contain unlabelled nodules; the clinically sharp version may be "a cancerous nodule beside a TB pattern", which no label separates |
| pleural effusion | does the base model itself drop the nodule? | 1,931 NIH films (1,061 patients); VinDr: 205 any reader, 47 with two of three readers, boxes overlapping at least 0.10 on 10 percent | composition is not needed (joint films exist); good as a training pair for the correction and as a check |
| consolidation | backup; same region | 911 NIH films; VinDr 124 / 27; 73 percent overlap | Paper 1 predicts the two fuse when they claim the same region (finding 2), so this is the hardest pair and a useful stress test |
| cardiomegaly | backup; heart can hide lower-lobe nodules | 192 NIH films; VinDr 279 / 69; 4 percent overlap | separate regions, so the easiest pair; low clinical sharpness |

**Pairs considered and dropped:** effusion with atelectasis (the fluid causes the collapse); cardiomegaly with
pneumothorax (49 NIH, 17 VinDr films); aortic enlargement with cardiomegaly (both rise with age, one silhouette);
lung opacity with fibrosis (nested labels); nodule with pneumothorax (16 VinDr films, NIH pneumothorax films carry
drains); silicosis with tuberculosis (no films held).

**Alternatives worth weighing** (our proposals, to check with a radiologist):
- **Nodule with a TB pattern defined by its non-nodular signs** (upper-lobe consolidation, cavitation, pleural
  thickening), so the two do not nest: the TB expert is trained or prompted to draw those signs, and the nodule is
  a separate expert.
- **Lung tumour with tuberculosis** from VinDr's PhysioNet labels, once held, as a real joint test set.
- **A development pair with joint films** (nodule with effusion) to train and validate the correction and the
  location head, then a transfer test on nodule with tuberculosis.

## Hypotheses, with what would count (to be fixed before any run)

- **H1, real films:** a nodule detector's AUC is lower when a second finding is present (the satisfaction-of-search
  effect for models).
- **H2, plausibility:** RoentGen-v2 draws each finding alone; if it cannot draw tuberculosis, the tuberculosis
  expert is needed; results are reported separately for findings it can and cannot draw alone.
- **H3, the fix:** on nodule with tuberculosis, 32 seeds, blind count: the correction with a location head and
  layout repair draws both on at least 16, plain composition on 5 or fewer, and a random change of the same size
  does no better than plain.
- **H4, worth it:** if the fixed composition does not beat pasting real nodules and editing (RadEdit) on downstream
  nodule-detector AUC on real films with both findings, the X-ray work reports that and stops building on
  composition.
- **Spatial prediction:** one finding dominates more when the two share a region: consolidation worse than effusion
  or cardiomegaly.

## Rivals

Plain composition; RoentGen-v2's joint prompt; best of N draws picked by a nodule detector at matched compute (cheap
and strong on synthetic scenes); pasting real nodules (NODE21) with and without a learned seam repair; RadEdit; the
same correction network without the experts' outputs (Paper 1's control, finding 3).

## Risks and open points

- NIH labels are mined from report text and noisy; VinDr has no patient column.
- The held tuberculosis set's original source is not recorded; it may contain unlabelled nodules.
- RoentMod drew a nodule on only 70 percent of prompts; an earlier project drew pneumothorax on 0 of 64.
- Paper 1's evidence is on synthetic shapes; transfer of the correction across pairs is untested on X-rays.
- A detector used inside layout repair is itself weaker when a second finding is present (the problem being
  studied), so its accuracy is reported per pair first, and it never scores its own output.

## Questions worth asking

1. Are nodule (or mass) and tuberculosis the right pair to compose, given that tuberculosis can itself appear as
   nodules? If not, how should the tuberculosis expert be defined so the two do not overlap?
2. Which other finding pairs have strong radiologist evidence that one hides the other, have separate training data,
   and have no joint dataset, so composition has a real job?
3. Is it sound to train a correction on pairs that have joint films (nodule with effusion) and apply it to a pair
   that has none, given that on synthetic scenes the local rule transferred but presence did not?
4. Is a mid-sampling "detect and insert the missing nodule" step (layout repair) clinically defensible, or does it
   make the generated nodule too easy to detect and so bias a detector trained on it?
5. What is the fairest test that the generated films help: downstream detector AUC on real films with both
   findings, reader studies, or both, and how many real joint test films are needed?
6. Which published work already composes medical-image generators per finding, and how does it handle findings that
   overlap in the same region?
