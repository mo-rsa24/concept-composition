# Paper 1: DCFM section

**Core path for the talk, seven slides:** D1a, D1, D1b, D2, D2b, D2d, D7. Everything tagged backup is for questions. Reading order of the core: what it is (D1), what goes in and out (D1b), the problem (D2), how a digit and a colour are composed (D2b), how the labels are hidden and a yellow 0 asked for (D2d), what it reports (D7).

Eight slides that explain DCFM (arXiv 2606.10153, ICML 2026) from the problem to how it differs from ours. One picture per slide, at most three plain bullets. The spoken detail is in [the script](../script.md) under "DCFM". The paper-by-paper coverage is in [the DCFM coverage map](../coverage-dcfm.md), and the facts are in [the facts sheet](../facts-new-work.md).

---

## D1a. What DCFM claims, against what, and how it did [core]

![What DCFM claims, against what, measured by what, and how it did](../figures/dcfm-claims.png)

- Claim: separate silos do not compose; independence across silos fixes it
- Against federated and mixture-of-experts baselines, on unseen combinations
- Not shown: a comparison with a model trained on pooled data; not stated: its sampler and architecture

---

## D1. DCFM at a glance [core]

![DCFM at a glance](../figures/dcfm-overview.png)

- Several data holders train locally and share only models
- A second stage makes the models agree
- Then it draws combinations nobody saw

---

## D1b. What goes in and what comes out [core]

![What goes in and what comes out: the output has the same shape as the picture](../figures/dcfm-shapes.png)

- In: a noisy picture, the time, and the label slots
- Out: a velocity, the same shape as the picture
- The ground truth is exact: the real picture minus the noise


---

## D2. The problem it solves [core]

![DCFM: the problem it solves and the idea](../figures/dcfm-regime-overview.png)

- Each holder sees only some combinations of attributes
- Federated averaging and mixtures of experts fail on the missing ones
- DCFM makes the attributes behave independently across holders

---

## D3. Stage I: local training [backup]

![DCFM Stage I](../figures/dcfm-stage1.png)

- Each client trains a flow model on its own silo
- The loss: match the true velocity
- Plus a penalty: the joint guess equals the sum of single-attribute guesses

---

## D4. DCFM-A: retrain against the peers [backup]

![DCFM-A](../figures/dcfm-a.png)

- Clients swap models, never data
- Each client retrains its own expert with the peers' models frozen
- Cost: about 4 forward and 2 backward passes per step

---

## D5. DCFM-B: one student [backup]

![DCFM-B](../figures/dcfm-b.png)

- Frozen teachers generate samples
- One student copies their velocities (the distillation)
- Cheaper to sample than a mixture of experts

---

## D6. How it draws a new combination [backup]

![DCFM sampling](../figures/dcfm-sampling.png)

- Start from noise and take small steps
- Each step adds one velocity per asked attribute
- Nothing is trained at this stage

---

## D7. What it reports [core]

![DCFM: what it reports](../figures/dcfm-results.png)

- Unseen pairs on Coloured MNIST: FID 9 to 12 against 18 to 38
- Robot planning: 53 to 55 percent against 30
- X-rays: sample pictures only, no table, and no combination held out

---

## D8. Where we differ [backup]

![DCFM and our method](../figures/dcfm-vs-ours.png)

- They combine attributes of one image; we combine separate objects
- They push the interaction to zero; we learn it
- We ran the like-for-like comparisons and lost on Coloured MNIST, CoInD's split and CelebA

---

## D2b. How a digit and a colour are composed [core]

![How a digit and a colour are composed in DCFM](../figures/dcfm-digit-colour.png)

- Every client has one network that knows both labels
- Each client saw only some digit-colour pairs
- DCFM takes the digit from one client and the colour from another

---

## D2c. What goes in, comes out, and is compared with [backup]

![What goes in, what comes out, and what it is compared with](../figures/dcfm-io-table.png)

- The output is always a velocity
- Stage I is compared with the true velocity; the student with the teacher's
- The student sees no real images

---

## D2d. How the labels are shown, and how you ask for a yellow 0 [core]

![How the labels are shown to the network, and how you ask for a yellow 0](../figures/dcfm-label-masking.png)

- The labels are inputs in two slots; in training a slot is sometimes hidden
- The output is a velocity, never a class score
- A yellow 0 is three calls on the same noisy picture, combined

---

## D2e. Our method on Coloured MNIST [backup]

![Our method on Coloured MNIST](../figures/ours-coloured-mnist.png)

- Separate digit, colour and unconditioned networks, frozen
- A small correction learned on the seen pairs
- Result on unseen pairs: 0.596 against 0.987 for the joint model

---

## D2f. The label slots [backup]

![The label slots: what the paper says, and the usual way they reach a network](../figures/dcfm-label-encoding.png)

- Each step draws a mask: both labels, one label or none; hidden means a null token
- How a label becomes numbers is not stated; a learned table is usual
- Nothing is a class score

---

## D9. Proposal: our method inside DCFM's silo setup [backup]

![Proposal: our method inside DCFM's silo setup](../figures/ours-in-dcfm-setup.png)

- Same silos and Stage I networks; ours learns what the sum misses
- Open choice: where the correction is trained when data cannot move
- Not run; parked as J5 behind J2: the plain sum with Langevin steps may be our strongest arm here

---

## D8b. Outside CLEVR: what we ran, and the result [core]

![Outside CLEVR the like-for-like comparisons were run, and the correction lost](../figures/outside-benchmarks.png)

- The same comparison on Coloured MNIST, CoInD's split and CelebA
- The correction lost on all of them
- CoInD's printed 52.38 percent is a scale only

---

## D2g. Exactly how a label reaches the network, and what learns [core]

![Exactly how the label reaches the network, and what learns](../figures/label-to-network.png)

- No text goes in: integers become one-hot vectors, then numbers by a learned table
- The picture takes its own path; the label only scales the blocks
- The error flows back into the picked table rows and every weight, not into the one-hot or the picture

---

## D10. The experiment: our method inside DCFM's setting [backup]

![Replicating DCFM's setting with our method](../figures/replicate-dcfm-with-ours.png)

- Same silos, same networks, same measures for every arm
- Arms: no fix, DCFM's fix reimplemented, and ours
- Parked as J5 behind J2 by the design session; their printed numbers are a sanity check only

---

## D11. Can our method be compared on DCFM's own experiments? [backup]

![Can our method be compared on DCFM's own experiments?](../figures/compare-on-dcfm-experiments.png)

- The toy and Coloured MNIST can be run; robot planning and X-rays cannot
- DCFM assumes no interaction; our correction learns one
- On their toy we expect our correction to give no help

---

## D8c. Four methods, one term [backup]

![Four methods, one term: what the plain sum misses](../figures/four-methods-one-term.png)

- CoInD and DCFM push the missing term to zero; CFGComposer estimates it and adds it; ours learns it
- Drawn by the supervisor session from the two papers read in full
- DCFM's sampler, guidance and architecture are not stated
