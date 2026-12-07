# Outside brief: how could composed experts beat a joint model?

This is a prompt for an outside assistant (ChatGPT), held until three results are in: D14 against D30
(little joint data, copying reported), D31 (3 red with 3 blue held out of all joint training) and D44 to D44c
(Coloured MNIST, unseen digit and colour combinations). Send it only if those go against the correction. Before
sending, replace each "pending" line below with the result from the supervisor record.

---

## The task

Propose at most three designs that could let two separately trained diffusion experts, composed with a small learned
correction, beat a single model trained on joint data. Each design must say what it changes, why the findings below
predict it should work, the single experiment that would refute it, and its rough cost on one 12 GB GPU.

## The setup

- **Data.** CLEVR-style scenes at 64 by 64 pixels: k red and k blue objects (k from 1 to 3), with at least one red
  object touching a blue one. 30,000 single-colour renders and 6,546 joint training scenes.
- **Experts.** Three EDM2-xs diffusion models (about 124 million weights each): a red expert and a blue expert, each
  told only a count from 1 to 3 and trained on single-colour scenes, and an empty-scene model.
- **Composition.** The plain sum, red guess plus blue guess minus empty guess, at each of 32 Heun steps.
- **Correction.** A small network (width 192) trained on joint scenes. It adds to the plain sum, and it is given a
  layout: one bump per object centre.
- **Best recipe.** The correction, plus:
  - layouts drawn by a rule from single-colour scenes;
  - four tries per case, picked on counts and contact by a learned counter;
  - a repair at step 14 and a removal of extra objects at step 18;
  - autoguidance with weaker experts on steps 23 to 31.
- **Rival.** The same EDM2-xs trained on the joint scenes, given the same layout, tries and pick.
- **Measures.** Counts right and contact, judged by blind reviewers on 626 held-out cases. Also KID, and the copying
  share: the fraction of pictures nearer a training scene than any held-out real scene is.

## What is measured, with the run behind each

1. **The best recipe's numbers are real.** It scores about 614 counts right and 621 contact of 626. Within 1 point on
   647 sealed cases never used for tuning (D23). Within 5 to 7 cases across three training seeds (D26).
2. **The rival ties at full data.** Given the same layout and pick, the joint model scores contact 624 against 614 and
   counts 612 against 617, at about a fifth of the network calls (EXP-G-06, D24).
3. **The layout carries most of the contact, for both sides.** Moving the touching pair 2.5 pixels apart keeps 0.885
   of our contact and 0.932 of the rival's (D25).
4. **Small joint models win by copying.** At 100 and 500 joint scenes, the joint model trained long enough scores 0.96
   and 0.85 on counts-and-contact against our 0.24 and 0.16. But 375 and 333 of its 384 pictures are nearer a training
   scene than any held-out scene. Ours copy almost none (D5b).
5. **The count label is scene-wide.** Changing the red expert's label from 1 to 3 changes its output on blue objects
   2.7 times as much as on red ones. The blue expert shows the same effect at 1.6 times (D42).
6. **The experts' count call sits near 3.** It does so for any mix of colours: the red expert calls 2.72 on 1 red and
   2 blue, and 2.98 on 3 red (D37).
7. **The correction's main parts own a colour.** Switching off its strongest feature removes blue objects in 142 of 256
   pictures; the second removes red in 186 of 256. None of its features sits at the seam where red meets blue (D36).
8. **Fixed regions fail.** Routing each expert to its layout region, with or without hiding the other colour's objects
   from it, draws almost nothing. Pasting lone pictures together does better (D33, D38).

## Pending results (fill in before sending)

- D14 against D30, at 500 and 1,000 joint scenes, with copying: pending.
- D31, 3 red with 3 blue held out: pending.
- D44, D44b and D44c, Coloured MNIST unseen combinations: pending.

## Limits

- No design that needs more joint data than the rival gets.
- No design that wins by copying training scenes.
- Every comparison gives the rival the same layout, tries and pick.
- Designs that only re-weight or route the experts' outputs at fixed regions have failed here (finding 8). Explain why a
  proposal escapes that.
