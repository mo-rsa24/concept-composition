# Paper 1: how our best method works

Four backup slides on the parts of the best version: the step timeline, the layout input, the repair, and autoguidance. Facts come from the code docstrings and the design entries in `supervisor.md` (30 November to 5 December); the spoken detail is in [the script](../script.md) under "How our best method works".

---

## M1. The 32 steps, and why each choice sits where it does

![The 32 steps of our best method](../figures/method-timeline.png)

- Steps 0 to 15 decide the layout and the counts
- A repair at 14 and 18, a pick at 22, autoguidance at 23 to 31
- Each placement came from a registered screen, not from theory

---

## M2. The layout input

![The layout input](../figures/method-layout-input.png)

- Two 64 by 64 maps of object centres, red and blue
- Taken from a training scene of the same count, so it is joint data at sampling time
- Blind counts rose from 600 to 617; 0.40 of pictures sit nearest the scene they were given

---

## M3. The repair at step 14

![The repair at step 14](../figures/method-repair.png)

- Look ahead to the finished picture, because step 14 is too blurry to count
- Copy an object for a missing one; blank the smallest for an extra one
- Hold the edit for 8 steps

---

## M4. Autoguidance

![Autoguidance](../figures/method-autoguidance.png)

- Push each expert away from a weaker copy of itself, weight 1.5
- Only on steps 23 to 31: earlier it moved the layout and lost objects
- Halves the realism score with counts kept
