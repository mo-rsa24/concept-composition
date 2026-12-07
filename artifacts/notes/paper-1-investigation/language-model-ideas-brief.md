# Can we understand a diffusion "interaction" the way we understand language models?

A brief for an open discussion with another assistant. It stands alone: it describes a small image-generation system,
what we have learned about where it fails, and an idea borrowed from how people study language models. It ends with the
questions we want to talk through. Plain language throughout; every number says what it counts.

## The system in one paragraph

We generate small pictures (64 by 64 pixels) of simple 3D scenes: red objects and blue objects on a grey floor, made with
a renderer called CLEVR. We have three separately trained image generators, called experts: one that only ever saw
pictures of red objects, one that only saw blue objects, and one that only saw empty floors. Each is a diffusion model:
it starts from random noise and removes noise over 32 steps until a picture appears. The red and blue experts are told
how many objects to draw (1, 2 or 3). We want pictures with k red and k blue objects touching each other, without
training one big model on many such joint pictures. The simple way to combine the experts is to add their guesses
together: red guess plus blue guess minus empty guess (the "plain sum"). That fails, so we train a small extra network,
the "correction", on a few thousand joint pictures, and add its output to the plain sum at every step.

## What a "score" is, in plain words

At each step, each expert looks at the noisy picture and guesses what the finished picture will be. The score is the
direction from the noisy picture towards that guess. The random noise added during training has no meaning; the guess
does, because it depends on everything the expert learned. Our correction is the difference between what a model
trained on joint pictures would guess and what the plain sum guesses. So it is also picture-shaped: it says, at each
pixel, how the plain sum's guess should change.

## What we found today

**1. Each expert counts every object, not only objects of its own colour.** We measured how well each expert's
denoising fits rendered joint pictures when told 1, 2 or 3. On 3,273 renders with known counts, the count that fits best
matches the total number of objects (red and blue together, capped at 3) far better than the expert's own colour:

| Expert | Matches its own colour's count | Matches the total number of objects |
|---|---|---|
| red | 44 percent of renders | 76 percent |
| blue | 37 percent | 87 percent |

That table alone does not prove the point: always answering "3" matches the total on 84 percent of renders, because
many renders hold three or more objects. The evidence is the slice where the expert's own colour is held fixed. With
exactly one red object, the red expert's average best-fit count is 1.69, 2.29 and 2.70 as one, two or three blue objects
are present; with one blue object, the blue expert's is 1.91, 2.66 and 2.96 as red goes from one to three. Objects of the
other colour raise the count. This makes sense: each expert only ever saw its own colour, so nothing taught it the
difference between "how many objects" and "how many of my colour". Whether it counts the other colour's objects as its
own, or only reacts to the extra shapes, is not yet separated.

**2. That explains how the plain sum fails.** Told k, each expert pulls the picture towards k objects of any colour,
and both pull towards the same k places. The plain sum therefore draws k objects, each a dark red-and-blue blend, where
2k separate objects were asked: one blend for 1 and 1, two for 2 and 2, three for 3 and 3. The real pictures show
exactly this.

**3. The biggest single improvement came from telling the correction where each object goes.** We give it a "layout":
two small maps marking where each red and each blue object's centre should be. Layouts can be made by a simple rule, with
no joint pictures. This fits finding 1: the layout tells each expert which places are its own.

**4. Where the correction does its work.** We recorded the correction at all 32 steps on 96 pictures. From the first
step, it places separate red and blue objects where the plain sum has only a grey haze. Through the middle steps it keeps
recolouring whole objects, because the experts keep pulling them back towards blends. At the last step it is tiny and
traces the outline of every object. Measured: it works about twice as hard per pixel where red meets blue as on the
other edges of the same objects, at nearly every step. So it is not a small "touching spot" fixer; most of its work is
undoing the blend over whole objects.

**5. A joint model given the same help does as well.** When a single model trained on all the joint pictures is given the
same layout and the same way of choosing among several attempts, it matches our system on counts and contact, using about
a fifth of the computation. Where our approach may still win is with few joint pictures (500 or 1,000 instead of 6,546),
or on a combination never seen together in training (3 red with 3 blue); both are being tested now.

## The idea borrowed from language models

Language models store meaning in their hidden layers. Researchers did not design a "grammar part" in advance; they
trained the model, looked inside, found the parts that had formed on their own, gave them names by looking at what
switches them on, and then switched each part off or turned it up to see what changed in the output. Tools for this
include probes (simple readers trained on hidden layers) and sparse autoencoders (which split hidden activity into many
parts, few active at once).

The owner's idea: the interaction between two objects might be understood the same way. Imagine a correction built
like a vision-language model, with separate heads for count, colour or identity, touching, and style, whose outputs add
up to the score. Once trained, we could map how these parts relate, much as word embeddings can be plotted so related
words sit near each other, or project attention maps onto the score to see what attends to what.

**What we have done towards this.** An experiment now running takes the trained correction's last hidden layer at every
pixel and step, splits it into 64 parts with a sparse autoencoder without telling it what to look for, has reviewers name
each part blind from the picture patches where it fires most, then checks each name against the renderer's ground truth
(contact, edges, shadows, which object is in front, counts). It then switches the 8 strongest parts off, and doubles
them, beside a random direction of the same size, to see what changes in the pictures.

**What we already know about attention and named parts here.**

| Tried | Result |
|---|---|
| Self-attention inside the correction, so every part of the picture sees every other part | counts improved, but short of the bar set in advance |
| One attention "slot" per requested object, matched to the real objects | counts up by 22 of 626 cases: the one attention design that worked |
| Extra training targets that name a job (object outlines and which object is in front) | counts up by 10, contact down by 13 cases: worse |
| Pushing the experts' hidden layers along a direction chosen in advance | no effect |
| A count head as a push from a trained object counter | failed |

Two of the imagined heads already exist outside the correction: the layout does the identity job, and a guidance method
using weaker copies of the experts does the style job.

**Our advantage over language models.** The renderer gives the exact truth for every pixel: which object is there, its
colour, whether it touches another, which is in front. Language models never had such an answer key.

**Our handicap.** Language models had enormous training data, which is partly why clean parts formed. We may have only a
few hundred joint pictures, so parts may not form as cleanly.

## Questions for the discussion

1. Is finding 1 (experts trained alone count all objects) a known result? Is there work on making a single-concept
   model's condition mean "my concept only", without showing it other concepts?
2. If the interaction's main job is assigning each place to one expert, is there a better way to do that assignment than
   a layout drawn by a rule, still using no joint pictures?
3. Which tools from language-model interpretability transfer best to a convolutional network whose output is a picture:
   probes, sparse autoencoders, steering vectors, attribution, something else? What pitfalls should we expect?
4. If the hidden layer shows a part that means "this object belongs to red", how would you turn that into an
   architecture: a dedicated head, attention between object slots, or a different condition given to the experts?
5. With only a few hundred joint pictures, which design would let parts like "touching" form cleanly? Would the renderer's
   ground truth be better used as training labels, or only for checking after training?
6. Could the counts or colours be represented to the network as something richer than a single label, the way a text
   encoder turns a sentence into many vectors? What would a "sentence" about a scene be here?

Please answer in plain language, say which ideas you think are most likely to work and why, and mark any paper you cite
that you are unsure of.
