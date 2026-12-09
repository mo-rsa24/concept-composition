# Paper 1: CFGComposer section

Four backup slides on CFGComposer (arXiv 2611.15101), the closest prior art. The PDF is not on disk, so equation, page and table numbers come from [the project's reading note](../../../notes/progress/noise-text-critic/01-reading/cfgcomposer.md); see [the coverage map](../coverage-cfgcomposer.md). The spoken detail is in [the script](../script.md) under "CFGComposer".

---

## C1. Two frozen experts plus a joint model

![CFGComposer: two frozen experts plus a joint model](../figures/cfgcomposer-regime.png)

- Speech audio and a gesture caption make one motion sequence
- Two experts are frozen; one joint model is trained on 775 clips
- Learning the missing term from joint data collides with our idea

---

## C2. How the joint model is trained

![CFGComposer: how the joint model is trained](../figures/cfgcomposer-training.png)

- Predict the real clean motion from a noisy one
- A plain mean squared error
- Only the joint model is trained here

---

## C3. The sampling rule, and our rebuild

![CFGComposer's sampling rule, and what happened when we rebuilt it](../figures/cfgcomposer-sampling.png)

- Product of the experts plus lambda times the joint model's difference
- Our rebuild on touching objects chose lambda 1.0, the joint model alone
- That early version lost on counts and won on contact

---

## C4. What it reports

![CFGComposer: what it reports](../figures/cfgcomposer-results.png)

- Ahead on four of five measures, one run, no seeds
- Most of the gain is already at lambda 1
- No qualitative pictures available to us
