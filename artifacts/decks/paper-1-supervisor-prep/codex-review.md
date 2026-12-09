# Codex review of the figures: what was said and what the loop does about it

Codex read 13 figures (job 20261208-064329-877cd8). Each row below is one figure, what Codex found, and the ruling. Rulings are the loop's own decisions. A figure that Codex wants cut hard is kept in full as an appendix figure, and the main talk gets a simpler version, so no explanation is lost.

| Figure | Codex's main finding | Ruling |
|---|---|---|
| ICLR reviews | Box sentences too long; name the joint model in the top response; use the freed space | Apply: shorten the boxes, name the joint model, enlarge the boxes |
| Related work | Drop the arXiv ids; "pushed to zero" is unclear; highlight the Ours column | Apply: ids to the script, plainer cells ("interaction removed"), pale highlight on Ours |
| Figure 1 (one request) | Far too dense for the talk | Apply: a five-stage simple version for the main talk; the current one goes to the appendix |
| Figure 2 (inside one expert) | Teaches the whole block at once | Appendix as it is; the main talk does not need it |
| Figure 3 (the correction network) | Mixes architecture, conditioning and score geometry | Appendix as it is; the script says it in two sentences |
| Figure 4 (the plain sum) | Three explanations in one; keep the overlap picture and the four example pictures | Apply: a new main figure from panel C and the four pictures; the current one goes to the appendix |
| Figure 5 (sampler) | 32 tiny boxes; replace with four labelled phases | Apply: a four-phase main version; the current one goes to the appendix |
| Evaluation | Three slides in one; remove three of the six shuffled thumbnails | Apply: shorter headings, three thumbnails, "right means exact counts and red touching blue" |
| B1 (counts and touching) | Title invites a win story, the result is a near tie; add differences; define the measures | Apply: title "Ours and the joint model are close", difference labels, defined measures. Decline paired dots: bars on the full axis stay, so the near tie is not exaggerated |
| B3 (cost) | Define "right"; crop the axis | Apply the wording and a title that says the near tie. Decline the crop: the full axis is the honest picture |
| B5 (data needed) | Footer too long; plainer labels; paired dots | Apply the labels and a shorter footer. Decline paired dots, for the same reason as B1 |
| Qualitative | Label each pair with the joint model's miss; counts in large type | Apply: the large counts, "fully right means exact counts and touching". The per-image miss label needs the reviewers' call per picture and is applied from the calls files |
| B6 (where we fall short) | Lower half packs five topics; keep only the failure gallery | Apply: failure gallery plus "606 of 626 fully right"; the five tiles move to a limitations slide that reuses B3, B5 and the Coloured MNIST bars |

## Facts Codex flagged

| Flag | Answer |
|---|---|
| "right" means different things in different figures | Checked: 617 is exact counts, 614 is red touches blue, 606 is both. Every result figure will define its measure on the image |
| the test behind "+14, p 0.035" is not named | Taken from supervisor.md (D30, paired comparison on the same requests). The script names it; the exact test is an open question for the Paper 1 supervisor |
| 7 + 2 + 11 misses against 606 fully right | 606 + 7 + 2 + 11 = 626, so the three miss types do not overlap. Confirmed |
