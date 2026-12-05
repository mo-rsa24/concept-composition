# Paper 2: the story so far

## The question

Ask SDXL for two different animals and it often gets one of them wrong. Paper 2 asks how to make it draw both,
each clearly itself.

<a href="../../../results/what-co3-still-gets-wrong/co3-one-picture-per-outcome.png"><img src="../../../results/what-co3-still-gets-wrong/co3-one-picture-per-outcome.png" width="900" alt="Five CO3 pictures: two clear, hybrid, borrowed part, two of one kind, extra subject"></a>

## Words this uses

| Word | Meaning |
|---|---|
| CO3 | a published method that combines two prompts while SDXL draws, with no training. It is our starting point |
| dial | a very small set of extra weights (a rank-4 LoRA) added to SDXL, with a strength knob. At strength 0 the picture is CO3's |
| two clear | the success call: one whole, recognisable animal of each asked kind |
| blind reviewers | fresh Claude agents who see each picture alone, without knowing which method drew it |
| step | SDXL draws a picture in 50 steps, from noise (step 0) to finished (step 50) |

## The history

<a href="../../../results/what-co3-still-gets-wrong/paper-2-history.png"><img src="../../../results/what-co3-still-gets-wrong/paper-2-history.png" width="520" alt="Seven turns of Paper 2, oldest at the top"></a>

**Where it started.** The earlier correction work showed that what a plain combination of prompts lacks can be
measured, that adding it back in steps 0 to 10 is enough to get two animals, and that a small adapter can learn
it. We then tried pushing SDXL with a small classifier. On cat and dog, over 128 seeds, judged by eye, that push
gave 54 good pictures, the single sentence "a cat and a dog" gave 69 and CO3 gave 101. Added on top of CO3, our
push did not help (7 of 96 against CO3's 11).

**What Paper 2 became (26 November).** Small dials added to CO3, one per property, with identity first and a
later step to stop dials interfering with each other.

**Measuring came next (27 November).** Every automatic judge we tried failed to tell close species apart, so
blind reviewers became the measure.

**First attempts at the dial (28 and 29 November).** The dial was trained to raise a weak judge's score. Acting
on steps 40 to 50 it barely changed any picture. Moved to steps 6 to 16 it changed pictures and made results
slightly worse: 22 of 48 two clear, against CO3's 26 and a random dial's 27.

**Preference training (29 and 30 November).** The dial was shown pairs (a good picture and a failed one) and
trained to prefer the good one. The first pairs also differed in style, and the dial learned a flat poster
style. With 16 hand-checked pairs that differ mainly in identity, it preferred the good picture on 16 of 16
pairs it trained on and about 9 to 10 of 16 new ones.

**Outside review (1 and 2 December).** SDXL draws 66 of 74 species when asked for one alone. Bounded Attention, a
rival that keeps each animal's region separate, did not beat CO3: 29 of 48 with CO3 and 28 alone, against 31.
It removed hybrids and added extra animals. Paper 2's GPU work then paused so that Paper 1 could go first.

**Now.** With more pairs, the preference dial picks the good picture on 5 of 10 new pairs (the bar is 7). The
count of two clear pictures, which is what matters, has not been judged. The job that redraws CO3 and the dial on
one card is written and not submitted. The second dial (DreamSync) stopped partway through training.

## Decisions and why

| Decision | Reason | What could be said against it |
|---|---|---|
| Animals, including look-alike pairs | failures are easy to see and hard to fix | says nothing yet about objects or colours |
| Build on CO3 | the strongest method on our cat and dog count | that comparison is one pair; CO3 still fails about half our hard test pictures |
| Train a small dial | training-free additions had not helped on CO3; a small adapter had learned the earlier correction. The first reason is my reading, not a recorded one | on 24 November you preferred leaving SDXL's weights untouched |
| Identity first | count and binding already have strong papers; identity inside a two-animal picture does not | it is also the property hardest to judge automatically |
| Judge blind, by reviewers | automatic judges were wrong on 0.20 of pictures at best; the bar was 0.10 | no human check of the reviewers is recorded |
| Act on steps 6 to 16 | late steps changed almost nothing; restarting a picture shows its outcome is mostly settled by about step 10 | the rule written beforehand pointed to step 40; step 10 is a later reading that you have not confirmed |
| Train from preferences | needs no automatic judge, only picks | has not carried to new animals |
| Match pairs on everything except identity | mismatched style taught the dial style | matching is only partial |
| Keep a random dial beside the real one | shows whether any change would do as well | none |
| Fix pass numbers before results | stops a weak result being read as a good one | none |

**The pass number.** The dial must give at least 0.20 more two clear pictures than CO3 on the same pairs and
seeds (13 more of 64), with a paired test (McNemar) below 0.05.

## The papers and what we took from them

These were reviewed with assistant help; the [literature review](paper-2-literature-review.md) lists 72 arXiv
ids checked against arXiv. **Opened** means the abstract or paper was read. **Recalled** means it must be read
again before it is cited.

| Job | Paper | What we took | How far read |
|---|---|---|---|
| Base | [CO3](https://arxiv.org/abs/2509.25940) | the starting method | opened |
| Shape of the dial | [Concept Sliders](https://arxiv.org/abs/2311.12092) | one small adapter per property, with a strength knob | opened |
| When to act | [CAST](https://arxiv.org/abs/2609.39441) | train where the model decides that property | opened |
| When to act | [Be Decisive](https://arxiv.org/abs/2505.21488) | layout is set by the starting noise | opened |
| Training signal | [Diffusion-DPO](https://arxiv.org/abs/2311.12908) | learn from preferred pictures, no judge needed | recalled |
| Training signal | [DreamSync](https://arxiv.org/abs/2311.17946) | keep only good pictures and fine-tune on them | opened |
| Training signal | [DRaFT](https://arxiv.org/abs/2309.17400), [AlignProp](https://arxiv.org/abs/2310.03739) | train on a judge's score; this was our first route | recalled |
| Rival | [Bounded Attention](https://arxiv.org/abs/2403.16990) | keeps similar subjects from mixing; we ran it | opened |
| Judging | [VQAScore](https://arxiv.org/abs/2404.01291) | ask a vision model yes or no; failed on close species | opened |
| Judging | [When Identities Collapse](https://arxiv.org/abs/2603.26078) | common image scores miss two of one kind | opened |
| Stacking later | [Orthogonal Adaptation](https://arxiv.org/abs/2312.02432) | keep several adapters from interfering | recalled |

## Why the method is what it is

- **CO3 underneath**, so the dial only has to fix what is left over.
- **A small dial**, so that strength 0 gives exactly CO3 and any change can be traced to the dial.
- **Early steps only**, because that is where pictures still change.
- **Preferences as the signal**, because no automatic judge can tell the animals apart.
- **Blind judging on animals the dial never saw**, because a dial that only fixes its training pairs is not a
  method.

**What is not justified by any experiment of ours.** Rank 4, attention layers only, and the exact window 6 to 16
have not been compared with alternatives. The case that a LoRA is the right place to fix identity is open.

## Where this leaves us

No dial has beaten CO3. The dial can learn identity on animals it was shown; carrying that to new animals is the
unsolved part, and it is the question your ChatGPT prompt asks.

Sources: [Paper 2 executive summary](paper-2-executive-summary.md) (every experiment, with its entry in the
[supervisor page](supervisor.md)), the supervisor entries of 1 and 2 December, and
[the Paper 2 record](paper-2-record.md).
