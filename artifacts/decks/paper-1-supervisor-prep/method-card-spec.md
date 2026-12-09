# The method card: one fixed layout for every method figure

Every method we explain (ours, DCFM, CFGComposer, and CoInD if it is asked) is drawn on the same layout, so a supervisor reads each the same way and compares them by eye. A method with several parts gets one card per part and one overview card above them.

## What every card shows, left to right

1. **Data in.** Real pictures or a named example, with the count and where it comes from. Say which data each network sees (for example "each client's own silo", "775 joint clips").
2. **Network.** A simple box in the network style of the method's own architecture (a U-Net as a U, a transformer as a block stack). Under it: what the network is, its size, and whether it is trained or frozen (frozen boxes faded grey, trained boxes tinted).
3. **Output.** Say what comes out, in one plain word and its shape: a picture guess, a noise estimate, a velocity, a score, an embedding, a single number. Show one real example where one exists.
4. **Ground truth.** What the output is compared with, drawn as the real thing (the clean scene, the true noise, the joint model's guess). If there is none, say "no ground truth" and what is used instead.
5. **Loss, simply.** One plain sentence on the diagram: "how far the output is from the truth, squared, weighted by noise level". Below it, the paper's real equation, typeset, with its equation number and one line per symbol.
6. **Moving parts.** One short list under the card, each answered yes or no with a number: how many networks are trained; whether any network is distilled into another; any tricks (a penalty term, masked labels, condition dropout, a mixing weight); what runs only at training and what runs only at sampling.

## Training and sampling are two cards

If the method trains one way and samples another, draw the training algorithm as one card and the sampling algorithm as a second card, joined by the saved network between them. The maths that links them (for example the rule that combines guesses at sampling) sits on the arrow between the cards.

## Rules for the drawing

- One new idea per box; labels are plain words; no symbol appears without a word beside it.
- The paper's own equation is quoted exactly with its number, and our plain sentence is placed above it, never instead of it.
- Quantities from the paper's tables go on a second card per method: dataset, quantitative result, qualitative picture. A picture from the paper is cropped with its own caption and figure number.
- A part we could not read or confirm is drawn dashed and says "not confirmed" and is listed in `open-questions.md`.
