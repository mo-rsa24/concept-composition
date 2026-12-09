# Paper 1: slides

Thirteen slides, then backup slides. Each slide has one title, one picture and at most three short bullets. The spoken explanation is in [the script](../script.md); the pictures are in [the figures folder](../figures/). The slides carry the main points only, and the numbers live inside the pictures.

---

## 1. Paper 1: learning how two things interact

No picture.

- Two frozen experts, one small learned correction
- A month of experiments, one story

---

## 2. Where we started

![From the ICLR reviews to this paper](../figures/story-iclr-reviews.png)

- Our first attempt went to ICLR
- The reviewers asked for fair comparisons and unseen tests
- This paper answers those asks

---

## 3. Why touching objects

![Why the plain sum misses touching objects](../figures/ladder-0p5-plain-sum-simple.png)

- A clean test: the answer can be counted
- Two experts, each right alone
- Together they miss objects that touch

---

## 4. Who is close to us

![How our method differs from the closest papers](../figures/story-related-work.png)

- Two nearby papers: DCFM and CoInD
- They combine attributes of one thing
- We combine separate objects and keep the experts frozen

---

## 5. Our method

![One request, from noise to the picture we keep](../figures/ladder-0p5-overview-simple.png)

- Three frozen experts make separate guesses
- Their plain sum misses the interaction
- A small trained correction fixes it

---

## 6. How a picture is made

![One denoising step, repeated 32 times](../figures/ladder-0p5-sampler-simple.png)

- One small step, repeated 32 times
- Repair and removal steps fix the object count
- Four tries, the best one is kept

---

## 7. How we test

![What we test, and how reviewers score it](../figures/story-evaluation.png)

- 626 requests never used in training or tuning
- Blind reviewers count the objects
- The same requests for every method

---

## 8. Counting and touching

![Ours and the joint model are close](../figures/results-b1-table.png)

- Ours and the joint model are close
- Joint is slightly better at touching
- Same blind sheet for both

---

## 9. Same request, both methods

![Each method has requests only it gets right](../figures/story-qualitative.png)

- Same layout, same request
- Each method has misses the other avoids
- A near tie in the pictures

---

## 10. How much data it needs

![Ours reaches similar counts with fewer joint scenes](../figures/results-b5-data-needed.png)

- Both methods get the same joint scenes
- With a fifth of the data ours is close to full-data results
- A second seed decides on Friday

---

## 11. What it costs

![A near tie, but ours uses about 3 times the network calls](../figures/results-b3-counts-against-calls.png)

- About the same quality
- About three times the network calls
- A price we state openly

---

## 12. Where it stops

![Where our method still fails](../figures/results-b6-where-we-still-fail.png)

- Few misses, and we can see which kind
- Coloured MNIST is a loss for now
- Coloured MNIST, CoInD's split and CelebA: run and lost

---

## 12b. Outside CLEVR

![Outside CLEVR the like-for-like comparisons were run, and the correction lost](../figures/outside-benchmarks.png)

- The same comparison on three other data sets was run
- The joint model wins clearly on every one
- Our claim stays the CLEVR result on how few joint scenes are needed

---

## 13. Takeaways and what is pending

![What we claim, and what backs it](../diagrams/claim-map.png)

- Close to the joint model, with far fewer joint scenes
- The price is more compute
- Friday: second seed, then the next datasets

---

## Backup slides

Each one points to a full figure kept for questions.

| Backup | Picture |
|---|---|
| The story in six steps | [story line](../diagrams/story-line.png) |
| Inside one frozen expert | [figure 2](../figures/ladder-0p5-expert-u.png) |
| The correction network | [figure 3](../figures/ladder-0p5-correction-net.png) |
| The plain sum, in full | [figure 4](../figures/ladder-0p5-plain-sum.png) |
| The sampler, in full | [figure 5](../figures/ladder-0p5-sampler.png) |
| One request, in full | [figure 1](../figures/ladder-0p5-overview.png) |
| The five limits tiles | [limits tiles script](../make-figures/results_fall_short_tiles.py) |
