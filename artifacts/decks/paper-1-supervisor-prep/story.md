# The story of the talk

The talk is the first meeting with the supervisors in a month, so it has one thread: **we tried this on animals and it was not enough, we found the idea that works on a cleaner problem, and here is what it does and where it stops.** Each slide below has one picture and at most three bullets. The spoken words for each slide are in [the script](script.md) once it is written. Numbers are blind-read counts out of 626 test requests unless a slide says otherwise; "touching" means a red object meets a blue one.

## The thread in six steps

| Step | What the audience should leave with | Slides |
|---|---|---|
| 1. Where we were | The ICLR attempt on animals, and what the reviews said | 2 to 3 |
| 2. Why this problem now | Touching objects on CLEVR is a clean test of composition | 4 |
| 3. Who is close | Two nearby methods exist, and how ours differs | 5 |
| 4. Our method | Two frozen experts plus a small learned correction | 6 to 7 |
| 5. What it achieves | Quality pictures, the counts and touching table, the data and cost curves | 8 to 11 |
| 6. Where it stops | The limits, what is pending, what comes next | 12 to 13 |

## Slides

**1. What this talk is** (no picture, title only)
- Paper 1: composing two concepts that touch, by learning how they interact.
- A month of experiments in one story, with the limits stated.

**2. Where we started: the ICLR attempt** (picture to build: `figures/story-iclr-reviews.png`)
- We submitted a correction learned on top of a product of experts for animals.
- The reviews asked for stronger baselines, the training pairs listed, a third concept, and a fair test on the same held-out pairs.
- *To confirm with you:* the review points above come from the reply plan; the owner checks them before the meeting.

**3. What we took from the reviews** (same picture, second half)
- Test against the same pairs and seeds as the baselines, with blind reviewers.
- Move to a setting where the answer can be counted: objects that must touch.
- Keep the idea: freeze the experts and learn only what the plain sum misses.

**4. Why touching objects on CLEVR** (`figures/ladder-0p5-plain-sum.png`, panel C and the four real pictures)
- Asked for 2 red and 2 blue objects that touch.
- The plain sum of the experts draws 2 dark objects where 4 were asked.
- Counts and touching can be read by anyone, so a claim can be checked.

**5. Who is close to us** (picture to build: `figures/story-related-work.png`)
- DCFM and CFGComposer are the nearest methods we found.
- Ours trains two separate experts and learns their interaction with a small correction.
- *Source needed:* what each of them reports. Nothing from them goes on this slide until the owner supplies it (see `open-questions.md`).

**6. Our method in one picture** (`figures/ladder-0p5-overview.png`)
- Three frozen experts: red only, blue only, empty floor.
- Their plain sum, plus one small trained correction (9.9 million weights).
- Four tries from different noise; a learned counter picks one.

**7. What the correction adds** (`figures/ladder-0p5-correction-net.png`, with the arrows panel of `figures/ladder-0p5-plain-sum.png` as backup)
- It reads the noisy picture, the three guesses and a layout of where objects go.
- It adds about 7 percent of the move the plain sum makes at noise level 1.
- It is the only part we train.

**8. The same request, joint model against ours** (`figures/results-b2-side-by-side.png`)
- Same request, same noise, same layout, four tries each.
- Blind reviewers count both methods about equally well.
- Where they differ is shown picture by picture.

**9. Counting and touching** (`figures/results-b1-table.png`)
- Our final version: 617 counts right and 615 touching of 626.
- A joint model given the same layout: 612 and 624.
- Without the layout and pick, our lead over the joint baseline is clear.

**10. How much data it needs** (`figures/results-b5-data-needed.png`)
- With about 20 percent of the joint scenes (1,300), the best recipe meets the target: counts 609, touching 618, against 613 and 620 with all of them.
- At 12 percent (800 scenes): 602 and 623. Copying is about zero.
- Against a joint model trained on the same scenes, the correction leads on counts in 2 of 4 cells (+19 at 800, +18 at 1,300 with augmentation); a second seed confirms on Friday.

**11. What it costs** (`figures/results-b3-counts-against-calls.png`)
- About 1,681 network calls per picture, against 530 for the joint model with the same layout.
- The cost comes from four tries and the repair steps.
- The cost buys no extra counts over the joint model once it has the layout.

**12. Where it stops** (`figures/results-b6-where-we-still-fail.png`, to be redrawn)
- With all the data, the joint model ties us.
- On Coloured MNIST the correction scored 0.596 against 0.987 for the joint model on unseen pairs.
- Realism by eye (a flatter, matte look) is a limit; it moves to Paper 2.

**13. Takeaways and what is pending** (no picture, or `figures/story-claim-map.png`)
- Learning only the interaction works with a fifth of the data a joint model uses to reach the same counts and touching.
- Pending: a second training seed, objects held out of all joint data, CelebA, and X-ray.
- Next: Paper 2 takes the appearance dial.

## Backup slides

- Figure 2: inside one frozen expert (`figures/ladder-0p5-expert-u.png`).
- Figure 4: the plain sum three ways (`figures/ladder-0p5-plain-sum.png`).
- Figure 5: one step and the 32-step recipe (`figures/ladder-0p5-sampler.png`).
- B4: where we started, what went wrong, what went right (`figures/results-b4-story.png`).

## What this story leaves out on purpose

- Any claim that we beat CoInD or DCFM: there is no measured comparison in the folder.
- Any claim about X-ray or CelebA: not yet read.
- Any statement that DCFM is unpublished: no source.
