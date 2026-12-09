# Paper 1: backup slides for the eight questions

One slide per question the supervisors may ask. Each has one picture and at most three plain bullets; the spoken detail is in [the script](../script.md) under "Backup: the eight questions". Facts and sources are in [the facts sheet](../facts-new-work.md).

---

## Q2. How is the correction trained?

![How the correction is trained: one step](../figures/q2-training-overview.png)

- Only the correction learns; the three experts are frozen
- Its output is added to the plain sum
- The loss asks sum plus correction to match the clean scene

Detail for the corrections network itself: [figure 3](../figures/ladder-0p5-correction-net.png).


---

## Q6. What is the split, where is the data from, how big is it?

![Where the data comes from and what each model uses](../figures/q6-data-split.png)

- All scenes are rendered by us, so counts are exact
- Experts see lone red, lone blue and empty scenes; the correction sees joint scenes
- Judged on 626 test requests never used in training or tuning


---

## Q8. What are the objective and loss functions?

![The loss, built one step at a time](../figures/q8-loss-derivation.png)

- The plain sum plus the correction is the guess of the clean scene
- The loss is the squared error of that guess, weighted by the noise level
- Only the correction is trained on it


---

## Q1. What happened to the LoRA idea?

![What happened to the LoRA idea](../figures/q1-lora-before-after.png)

- Stopped on 26 November: composition on cats and dogs could not be measured
- The same idea moved to CLEVR, where counts are exact
- The LoRA lives on in Paper 2 and in D49

---

## Q3. What is different about our approach?

![What is different about our approach](../figures/q3-what-is-different.png)

- Others push the interaction to zero or add back a whole joint model
- We keep the experts frozen and learn only the interaction
- The small correction reads each expert's output


---

## Q4. Have other papers written about this, and who do we compare against?

![Other papers, and who we compare against](../figures/q4-prior-work.png)

- On our task we run the rivals ourselves
- On their tasks we run our method in their setup
- Coloured MNIST, CoInD's split and CelebA: run and lost; Shapes3D and X-ray not run

---

## Q5. What is the significance of this result?

![What the result is worth](../figures/q5-significance.png)

- With scarce joint data, ours counts better than the joint model
- With all the data it ties on counts
- A second seed lands Friday


---

## Q7. Where does this leave chest X-rays?

![Where this leaves chest X-rays](../figures/q7-xray-status.png)

- X-rays are not in Paper 1's claim
- The data is ready; the scorer for both findings is the blocker
- The CLEVR data result is the argument for trying them

