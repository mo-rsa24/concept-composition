# Paper 1: the script

One paragraph per slide of [the slides](slides/slides.md), about 30 seconds each when read aloud. The method is explained here in plain language and nowhere else in the main talk. Every number is given with what it counts. Words in square brackets are notes to the speaker, not to be read.

## 1. Learning how two things interact

This paper is about drawing a scene with two kinds of object that must touch, a red one and a blue one, when each kind was learned on its own. Our idea is to keep what each model already knows, and to learn only the part where the two meet. Over the last month I ran a long series of experiments on this. Today I will tell you the story in order, and say clearly where it works and where it does not.

## 2. Where we started

We started with an earlier submission to ICLR 2027. It used a small learned correction on top of two models, for pictures of animals. Three reviewers read it. They asked for three things: compare us with other methods on the same requests, list exactly which pairs we trained and tested on, and test pairs we had never trained on, plus a third concept. This paper is our answer to those asks. [To confirm before the meeting: the exact wording and the scores of the reviews. The slide uses the points recorded on the paper-review board, submission 56173.]

## 3. Why touching objects

We moved to a setting where the answer can be counted: pictures of red and blue objects that must touch. Here is why it is hard. A red expert draws red objects well. A blue expert draws blue objects well. When we simply add their guesses, the sum keeps only the places where both experts agree, and it treats red and blue as independent. So it draws two dark objects where four were asked. Touching changes the scene, and the plain sum has no way to know that.

## 4. Who is close to us

Two papers are close to ours. DCFM combines attributes of one object, such as the colour and the shape of a digit, and each client retrains its own expert against frozen copies of its peers' experts, or one student is trained to copy them all. CoInD, "Enabling Logical Compositions in Diffusion Models", combines attributes that each write their own part of one image, using one network asked in four ways, and trains a penalty that pushes its both-labels prediction toward the sum of its one-label predictions, only at the combinations it has seen. It never discusses interacting objects. We combine separate objects that touch. Our experts stay frozen, and we learn the interaction from a few scenes where the objects do touch. [The arXiv numbers are 2606.10153 for DCFM, which its own first page gives as the 2026 International Conference on Machine Learning proceedings, and 2503.01145 for CoInD, from ICLR 2025. DCFM has no public code, so we have only the numbers it prints.]

## 5. Our method

Here is the method in one picture. We start from a noisy picture. Three frozen experts each give a guess: a red expert, a blue expert, and an empty floor model. We add the red and blue guesses and subtract the empty floor, which gives the plain sum. A small network, the only part we train, looks at the noisy picture and all three guesses, and adds what the sum is missing. That small network has about 10 million weights. Each frozen expert has about 124 million.

## 6. How a picture is made

A picture is made in 32 small steps, from pure noise to a clean picture. At every step the model makes a guess for the clean picture, and the picture moves part of the way toward that guess. In the step shown, it moves 28 percent of the way. We apply the correction twice on the first 16 steps and once after. At step 14 we repair missing objects, and at step 18 we remove extra ones. In the last steps we push each expert away from a weaker copy of itself, which sharpens the result. Finally, we make four tries from four starting noises, and a learned counter picks the best one.

## 7. How we test

We keep two sets of requests apart. 384 tuning requests are where we chose our settings. 626 test requests were never used in training or in tuning. They ask for between 1 red and 1 blue, and 3 red and 3 blue, objects. Blind reviewers count the pictures without knowing which method drew them, and the same requests are given to every method. A request is right when every colour has exactly the requested count and red touches blue. We compare with three drawings of the same request: the plain sum, a joint model trained on scenes where red touches blue, and ours.

## 8. Counting and touching

The two methods are close. On exact counts, ours is right on 617 of 626 requests and the joint model on 612. On red touching blue, ours is right on 614 and the joint model on 624, so the joint model is slightly better there. On both together, ours is right on 606 and the joint model on 610. Both methods read the same blind sheet. So at full data this is a near tie, and we say so.

## 9. Same request, both methods

Here are the same requests drawn by both methods with the same layout. Each method has requests it gets right and the other does not. Across the 626 requests, there are 15 where only ours is fully right, and 19 where only the joint model is fully right. The three examples on the slide are the first in order where ours is right and the joint model is not. They show what our method can do. They are not a claim that it draws better pictures.

## 10. How much data it needs

This is the main point. The joint model needs scenes where the red and blue objects touch. Ours learns only the correction from them. With 800 joint scenes, 12 percent of all of them, ours is right on 603 requests and the joint model on 597, each side with its better recipe. That difference of 6 is not significant, p 0.21. With 1,300 scenes, 20 percent, ours is right on 605 and the joint model on 591, a difference of 14 with p 0.035. The test is an exact one-sided McNemar test on the paired requests: 23 requests where only ours is right against 17 where only the joint model is, and 33 against 19. With all 6,546 scenes the two are close at 617 and 612. A second training seed on Friday will tell us whether the 1,300 result holds.

## 11. What it costs

The price is compute. Making one picture takes about 1,681 network calls for ours, and 530 for the joint model, which is about three times more. The quality is about the same, so this is a price and not a gain. A learned counter and four tries account for much of the cost. We state it openly because a supervisor will ask.

## 12. Where it stops

On the 626 test requests, 606 are fully right. The other 20 fall into three separate kinds: 7 have too many objects, 2 have too few, and 11 have the right counts but the objects do not touch. We also tried Coloured MNIST, where the task is to draw a digit in a colour not seen with it. Both the digit and the colour are right on 0.60 of the pictures for ours, 0.99 for the joint model, and 0.38 for the plain sum. That is a loss. We ran the same comparison on three other data sets, and it also lost: on the harder split from the CoInD paper ours is right on 0.28 against 0.85 for the joint model, and on CelebA faces with smiling men held out it is 0.19 against 0.81. The X-ray test is not run.

## 13. Takeaways and what is pending

Three things to take away. First, the method is close to the joint model on counts and touching. Second, it needs far fewer joint scenes to get there, and a second seed on Friday will confirm how far. Third, the price is more compute. Pending: that second seed and the X-ray test. The like-for-like comparisons with DCFM and CoInD were run and lost, so the claim stays the CLEVR result. Their printed numbers use different settings from ours, so I would not put them in a chart beside ours.

## Backup: the eight questions

### Q2. How is the correction trained?

We start with the three experts already trained and frozen: a red expert, a blue expert and an empty-floor model. Each training step takes a real joint scene, a red object touching a blue one, and adds noise to it. The three experts each guess the clean picture from the noisy one, and we add their guesses as red plus blue minus empty. That is the plain sum. The small correction, about 9.9 million weights, sees the noisy picture, the three guesses, the noise level, the asked counts and the layout. Its output is added to the sum, and the loss asks that the total match the clean scene. The loss is the squared difference between that total and the clean scene, weighted by the noise level, with a learned weight for each noise level. Only the correction receives any learning signal. Nothing is distilled and the experts are not retrained. No sampler runs during training. Training takes 48,000 updates. Source: the facts sheet, question 2.

### Q6. What is the split, where is the data from, how big is it?

Every scene is rendered by us with the CLEVR generator, at 64 by 64 pixels, so the object counts are exact. The red expert learns from 15,000 scenes with only red objects, 5,000 each with 1, 2 and 3 red. The blue expert learns from 15,000 blue-only scenes in the same way, and the empty-floor model from 5,000 empty floors. Each expert is a network of 124 million weights and sees 2 million images of its own scenes. The joint scenes, red touching blue, number 7,274. Of those, 6,546 train both the correction and the joint model we compare with, and 728 are held out to check realism and copying. We judge on requests, not on images: a request is the asked counts plus a starting noise. There are 384 tuning requests where settings were chosen, 626 test requests that were never used in training or tuning, 647 sealed requests kept unseen, and 256 reserved for the paper's final read. The data-size runs train on 500 or 1,000 of the 6,546 plus 300 validation scenes, which we count as 800 and 1,300 joint scenes.

### Q8. What are the objective and loss functions?

Every model uses the denoising loss from EDM2. For the correction we build it in steps. First the plain sum: the red guess plus the blue guess minus the empty-floor guess. Then we add the correction, the only part that learns, and call the total our guess for the clean scene. We square how far that guess is from the clean scene. On one toy pixel with a clean value of 0.9, a sum of 0.6 and a correction of 0.25, the squared error is 0.0025 with the correction and 0.09 without it. Those toy numbers are only to show the steps. Next we weight the error by the noise level: the weight is 8 at noise level 0.5 and about 4 at noise level 5. Last, EDM2 adds a learned uncertainty for each noise level, which lets the model decide how much each noise level matters. The object-centre version adds a centre-prediction term with weight 10. The experts and the joint model use the same loss with their own network as the whole denoiser. Source: the facts sheet, question 8.

### Q1. What happened to the LoRA idea?

The first version of this work trained a small low-rank add-on, a rank-32 LoRA, on pairs of cats and dogs in SDXL. We stopped it on 26 November because we could not measure composition reliably there. The detector counts animals but cannot tell a cat from a dog, the training targets were joint-prompt pictures that we admitted by eye, and the same seed and settings gave different pictures in three runs. The idea itself, learn what the separately trained models miss, moved to CLEVR, where the renderer gives exact ground truth. The LoRA lives on in two places: Paper 2's dials on SDXL, including the appearance dial for the shine that Paper 1 loses, and D49, a LoRA on each CLEVR expert trained on the few joint scenes, which is to be written on Friday.

### Q3. What is different about our approach?

Training-free composition, the plain sum, draws touching objects on none of the 626 requests: they blend into one blob. DCFM and CoInD combine attributes of one image and push toward zero the gap between the both-labels prediction and the sum of the one-label predictions (we call that gap the interaction; neither paper does); neither has been run on our CLEVR task, and DCFM has no public code. CFGComposer is the closest: it also adds a learned missing term to frozen experts, but the term is a whole joint model, mixed in with a fixed weight. When we rebuilt that rule here, the weight chosen on the tuning requests was the joint model alone. Ours keeps the experts frozen and trained apart and learns only the interaction, with a small network of 9.9 million weights that reads each expert's output. On the 626 test requests the final version gets contact right on 614 and counts right on 617, read blind. Source: the facts sheet, questions 3 and 4.

### Q4. Have other papers written about this, and who do we compare against?

Yes. The neighbours are Composable Diffusion, Reduce Reuse Recycle, SuperDiff, Bradley's work on projective composition, DCFM, CoInD, CFGComposer and Correction Training. On our own task, touching red and blue objects on CLEVR, we run the rivals ourselves: the joint model, which is the main rival, the plain sum, SuperDiff, pasting, Langevin correctors, and a mixture built like CFGComposer's. On the other papers' tasks we put our method into their setup and compare with their printed numbers. DCFM has no public code, so those comparisons mix settings. The comparisons we ran have all been lost: Coloured MNIST 0.596 against 0.987 for the joint model, 0.853 against 0.994 with the best recipe, the harder split from the CoInD paper 0.280 against 0.848, and CelebA 0.189 against 0.814. The Shapes3D run waits for a download you have to approve, and the chest X-ray run is written but not approved. These statuses are as of 9 December.

### Q5. What is the significance of this result?

When joint examples are scarce but single-concept models exist, reusing the frozen experts with a small correction counts objects better than a joint model trained on the same few examples. With 800 joint scenes, 12 percent of all of them, ours counts right on 19 more of 626 requests, 603 against 584, with p 0.006. That compares our 500 scenes without augmentation with the joint model's plain recipe. With 1,300 scenes, 20 percent, it is 18 more, 605 against 587, with p 0.011, comparing our 1,000 scenes with augmentation against the joint model's augmented recipe. Both wins survive a Holm correction over the four pairs, but they are the pairings where the joint model had its weaker recipe. If each side uses its better recipe, the gap is 6 at 800 scenes, 603 against 597, with p 0.21, which is not significant, and 14 at 1,300 scenes, 605 against 591, with p 0.035. All the tests are exact one-sided McNemar tests on paired requests. With all 6,546 scenes the two tie on counts and the joint model is better at touching, 624 against 614. On Coloured MNIST the joint model wins. A second training seed, D30c, lands on Friday 11 December, and the joint model's spread across training seeds is unmeasured.

### Q7. Where does this leave chest X-rays?

X-rays are not part of Paper 1's claim, because CLEVR was judged enough. The NIH ChestX-ray14 data, with its official lists, is already on the cluster. The blocker is measurement. The existing both-findings scorer passes only 159 of 1,061 real films that are labelled with both findings, which is 15 percent, so its verdict on a generated film cannot be trusted yet. The nodule detector reached an AUC of 0.693 against a bar of 0.75, so the effusion gap was not read. DCFM prints its X-ray FID and a utility score only as points on a plot, so there is no printed number to match. The planned run, D45, takes cardiomegaly with effusion against DCFM, and it is written but not approved. It has to start by building a scorer it can trust. The CLEVR result on how few joint scenes are needed is the argument for trying X-rays, because films with both findings are scarce.

## Backup: DCFM

### D1. DCFM at a glance

DCFM stands for Decentralized Compositional Flow Matching, from Morshed and Boddeti, published at ICML 2026. The picture is the whole method. Several clients each hold their own data and train a model on it. They swap the trained models, never the data. Then a second stage makes the models agree with each other, in one of two ways. In the end the models draw combinations of attributes that no client ever saw.

### D2. The problem it solves

Imagine robots that each saw only some conditions, rain, wind or rough terrain, and none saw all three together. Each holder has only some combinations of the attributes. The usual answers do not work. Federated learning averages the models, which assumes the average is coherent, and that fails when the holders have disjoint combinations. Mixtures of experts combine independent models while sampling, with nothing to make them fit. The paper's own toy shows it. One combination is missing, circled in the picture, and the three baselines fail to produce it, while DCFM does. The idea is to make the attributes behave independently across all the holders, using a penalty, without exchanging any data.

### D3. Stage I: local training

Every client starts by training a flow-matching network on its own data. The network outputs a velocity: the direction and speed to move a noisy picture toward a clean one. The ground truth is the true velocity of a straight path from noise to the real image. The loss has two checks. First, match that true velocity. Second, a penalty: the network's guess for two attributes together must equal the sum of its guesses for each attribute alone. A weight called lambda sets how hard the second check pushes. Labels are sometimes masked so the network also learns each attribute on its own.

### D4. DCFM-A: retrain against the peers

In DCFM-A the clients swap their Stage I models. Each client then retrains its own expert while the other clients' models stay frozen. A routing vector chooses which peer supplies which attribute. The loss asks that client a's guess for two attributes together equals the sum made from its own guess and its peers' frozen guesses. It costs about four forward and two backward passes per training step, against one and one for the baselines, and the models are swapped one to three times.

### D5. DCFM-B: one student

DCFM-A needs repeated rounds, because each updated model is matched to the peers' old models, not their updated ones. DCFM-B avoids that. Every client sends its model to a trusted server once. The frozen models, called teachers, generate samples by running their own flows from noise. One new student network learns to give the same velocity as the teacher at each of those samples. That copying is the distillation. The student also gets the same independence penalty. Sampling from one student is cheaper than running a mixture of experts.

### D6. How it draws a new combination

To draw a combination nobody saw, start from noise and take many small steps. At each step, take the unconditional velocity and add, for each asked attribute, how much that attribute changes the velocity, with a strength per attribute. In the picture the arrows are made-up numbers to show the idea. This rule is valid when the attributes are conditionally independent given the image, which is what the training penalty enforces. No training happens at this stage.

### D7. What it reports

On Coloured MNIST, with 100 digit-colour pairs spread over ten clients and half of the pairs on no client, the score of unseen pairs is an FID of 9 to 12 for DCFM-A and DCFM-B, against 18 to 38 for the three baselines. Lower is better. On robot planning the success rate on held-out moves is 53 to 55 percent against 30 for the best baseline. For chest X-rays the paper shows generated pictures of effusion with mass and of atelectasis with nodule, and plots its FID and a utility score only as points, so there is no number to quote. The number of samples behind each FID is not stated. The sampler, the guidance weights and the network architecture for Coloured MNIST are also not stated.

### D8. Where we differ

DCFM combines attributes of one image, such as a digit and its colour, and pushes the interaction between them toward zero. We combine separate objects that touch, and we learn the interaction with a small correction while the experts stay frozen. In DCFM the holders exchange models and retrain or distil them. In ours nothing passes between holders but finished experts and samples. A direct comparison does not exist yet, because DCFM has no public code. We run our method in their setup and compare with their printed numbers. We ran it and lost, on every data set we tried: Coloured MNIST 0.596 against 0.987 for the joint model and 0.853 against 0.994 with the best recipe, the harder split from the CoInD paper 0.280 against 0.848, and CelebA 0.189 against 0.814. CoInD prints 52.38 percent on its own palette, scorer and networks, which is a scale only. A Langevin corrector made the plain sum better than our correction on Coloured MNIST, at 2,049 network calls per picture against 315. The Shapes3D run waits for a download approval, and the X-ray run is written but not approved.

### D2b. How a digit and a colour are composed

It is not one network for digits and another for colours. Every client trains one network that is told both labels, a digit and a colour. In training the labels are sometimes hidden, so the same network can also be asked about the digit alone, the colour alone, or nothing. Each client has seen only some digit-colour pairs, but every digit and every colour is seen by somebody. To draw a yellow zero that nobody has, take the plain direction, add the change that the digit 0 makes, taken from a client that saw a zero in some other colour, and add the change that yellow makes, taken from a client that saw yellow on some other digit. That sum is the direction to move the noisy picture. The paper does not say how its two variants sample through this rule: it says DCFM-A is sampled as a mixture of experts and DCFM-B from one student, and nothing more. The yellow zero in the picture is from the paper's own Figure 5.

### D2c. What goes in, comes out, and is compared with

The output is always a velocity, an arrow for every pixel saying how to move a noisy picture toward a clean one. In Stage I the network receives a noisy real picture from the client's own data, the time, and its labels, some hidden, and it is compared with the true velocity of the straight path from noise to that real picture. In DCFM-A it is compared with that and also with the velocity the peers would give for the same labels. For the DCFM-B student the input is a noisy sample that a frozen teacher generated, with no real image anywhere. The student is compared with the teacher's own velocity at that same sample, and it also checks that its guesses for digit and colour add up. The student can learn from the teachers alone because the teachers can generate their own samples.

### D2d. How the labels are shown, and how you ask for a yellow 0

The labels are inputs to the network, in two slots, one for the digit and one for the colour. In training, the picture stays whole but a slot is sometimes hidden. A red 0 may be shown with both labels, a green 0 with only the digit, a red 2 with only the colour, a 3 with no label. The target is always the true velocity of that same picture. So with the colour slot hidden, the network cannot tell what colour to expect, and learns the direction that suits a 0 of any colour. Nothing here is a class score: the output is a picture-shaped velocity. To ask for a yellow 0, you call the network three times on the same noisy picture: with both slots hidden, with only the digit 0 shown, and with only yellow shown. You add the plain direction, the change that the 0 makes and the change that yellow makes. That is one small step, repeated from noise. The paper does not say whether its variants sample through these three calls; it says DCFM-A is sampled as a mixture of experts and DCFM-B from one student.

### D2e. Our method on Coloured MNIST

On Coloured MNIST we do something similar, but with separate networks. One expert is told only the digit, another only the colour, and a third is told nothing. All three are trained first and frozen. For a yellow 0, each gets one call. We add the digit expert and the colour expert and subtract the unconditioned model, which is the plain sum. Then a small correction, trained on the seen pairs, adds what the sum misses. In DCFM there is one network with hidden labels and a penalty that pushes the interaction toward zero. In ours there are three networks and the interaction is learned. On the 50 unseen pairs, digit and colour were both right in 0.596 of pictures for our correction, 0.987 for a joint model and 0.380 for the plain sum. The correction's misses are the digit, right on 0.596, not the colour, right on 0.999. That is a loss against the joint model.

### D1b. What goes in and what comes out

Take one Coloured MNIST picture, 28 by 28 pixels with 3 colour channels. The network receives three things. The first is the noisy picture, the same size, 28 by 28 by 3. The second is the time, one number that says how noisy the picture is. The third is the label slots, a few numbers for the digit and the colour, either of which may be hidden. What comes out is a velocity, and it has exactly the same shape as the picture, 28 by 28 by 3: one number for every pixel and every colour channel, saying how that value should change. The noise guess, the score and the clean-picture guess that other methods output are the same shape too, and differ only in what the numbers mean. The ground truth is exact arithmetic with no network: the real picture minus the noise. A step along the velocity moves the noisy picture toward the real digit. In the figure the velocity picture is the true one, drawn as a stand-in for what a trained network outputs.

### D2f. The label slots

The paper's own rule for hiding labels is its Eq. 8. Each training step draws a mask: with some probability both labels are shown, with some probability exactly one label is shown, and with some probability none. A hidden label is replaced by a special null token. The loss is the squared difference between the network's velocity for those masked labels and the true velocity of the same picture. The paper does not say how a label is turned into numbers for the network. The usual way is to look the value up in a learned table with one row per value plus one for the null token, and join the result with the time's numbers. A one-hot code is the same idea without the learned table. Either way the labels only go in; nothing predicts a class.

### D9. Proposal: our method inside DCFM's silo setup

Here is a way to make the comparison closer to apples to apples. Keep DCFM's setup: ten clients, a hundred digit-colour pairs with half unseen, an IID split and a skewed split, and the same label-masked networks from Stage I. Calling one such network with the digit only, the colour only and nothing gives the digit expert, the colour expert and the unconditioned model, so those networks already are our experts. DCFM then retrains them, or distils a student, so that the joint guess equals the sum of the single guesses. We would instead leave them and add a small learned correction. The one open choice is where the correction is trained when data may not leave a silo. Pooling the pairs is simplest and is what our D44 did, but it breaks their rule. One correction per client, with the peers frozen, keeps the rule. One correction trained on samples the networks generate also keeps it, but its target is the networks' own velocity. We would compare FID on seen and unseen pairs with their printed values, and add our own both-right measure. Nothing here has been run.

## Backup: CFGComposer

### C1. Two frozen experts plus a joint model

CFGComposer, arXiv 2611.15101, generates whole-body motion from speech audio and a gesture caption. It uses two frozen experts, one that turns audio into motion and one that turns text into motion, and one joint model trained on 775 clips that have both. The paper writes the joint score as the product of the two experts plus an interaction term. Its idea is to estimate that term as the joint model's difference from the product, and add it back. That is the same idea as ours, learning the missing term from joint data and adding it to frozen experts, so it collides with our claim and we cite it. What is different in ours is a small correction that reads each expert's output, separate touching objects, and how few joint examples are needed. Equation and page numbers here come from our reading note, because the PDF is not on our disk.

### C2. How the joint model is trained

Only the joint model is trained here. Each example is a noisy motion of 300 frames and 60 joints, the time, the speech audio, the caption and the gesture window. All conditions are dropped together one time in ten. The model predicts the real clean motion, and the loss is a plain mean squared error. It trains for 50,000 steps on 775 clips and keeps 195 for validation. The two experts were trained earlier, one for 300,000 steps on the full BEAT audio-motion data and one for 200,000 steps on gesture captions. The reading note does not say whether the joint model starts from the experts' weights.

### C3. The sampling rule, and our rebuild

At every step it takes the product of the two experts and adds back lambda times the difference between the joint model and the product. Lambda is 0.7. Written another way, it is a point on the line between the product and the joint model. In the paper, lambda 0 gives about 0.915 on the gesture-recall score, 0.7 gives 0.9916, and lambda 1 gives about 0.987, the first and last read from a plot. We rebuilt the rule on touching objects. On our 384 tuning requests, lambda 0.5, 0.7, 0.9 and 1.0 got the right counts on 79, 188, 244 and 245, so the rule picked 1.0, the joint model alone. Against it on the 626 test requests, our early version lost on counts, 351 against 382, and won on contact, 572 against 522.

### C4. What it reports

On the gesture-recall score the paper reports 0.9916 against 0.8018 for the best baseline. On a motion FID it is 27.18 against 62.31, and on the error inside the gesture window 0.0079 against 0.0139. A blind human rating of semantic accuracy gives plus 0.570 against minus 0.132 for DiffSHEG. On beat alignment the baseline is slightly closer to the real value, 0.1808 against 0.1826. Keep in mind that it is one run with no seeds, lambda was chosen on the same metrics that are reported, most of the gain is already at lambda 1, and the baseline product uses guidance weights that differ from the plain product. We have no qualitative pictures of its results because the paper is not on disk.

### Outside CLEVR (new slide 12b)

We ran the same comparison on three outside benchmarks and the correction lost on all of them. The score is the share of pictures with both attributes right on combinations never seen in training. On Coloured MNIST it is 0.596 for ours against 0.987 for the joint model, and 0.853 against 0.994 with the recipe's transferable parts and the best of four tries. On the harder split from the CoInD paper, with 19 of 100 pairs seen, it is 0.280 against 0.848. On CelebA with smiling men held out it is 0.189 against 0.814, and there our correction is below the plain sum, which scores 0.692. A Langevin corrector run for 20 steps on Coloured MNIST raised the plain sum from 0.380 to 0.637 and lowered our correction from 0.596 to 0.473, at 2,049 network calls per picture against 315. So outside CLEVR the joint model wins clearly everywhere we tested. The claim stays the CLEVR result on how few joint scenes are needed, which the second blind round decides on Friday.

### D2g. Exactly how a label reaches the network, and what learns

No text such as "0 red" goes into the network. The digit and the colour are integers. Each becomes a one-hot vector, a row of zeros with a single one, ten values for the digit and ten for the colour, joined into twenty numbers. That vector goes through a learned table, with one row per value, and the one picks its row. This is how the EDM2 networks that our method uses do it, from their source code; the DCFM paper does not say how its network takes the label. The picked rows are added to the numbers made from the noise level, and the result scales the channels inside every block of the network. The picture takes its own path through the blocks, and the label never touches its pixels. A hidden label is a block of zeros, so the table adds nothing for it. In training the loss compares the output with the target and the error flows back into the table rows that were picked in that step, into the noise level's small network and into every weight in the blocks. It does not flow into the one-hot or the picture, which are data.

### D10. The experiment: our method inside DCFM's setting

The proposal is to run our method in DCFM's setting. The data are Coloured MNIST with ten clients, a hundred digit-colour pairs, half of them seen by nobody, split two ways, evenly and skewed. Each client trains one label-masked network on its silo. Calling one network with the digit only, the colour only and nothing gives the three directions to add. Then three arms differ only in how the sum is fixed. Arm A does nothing. Arm B is DCFM's fix, which we would reimplement from the paper's equations because there is no public code. Arm C is ours: leave the networks alone and add a small learned correction, trained where the data is allowed to be, for example one per client with the peers frozen. All arms share our networks, our sampler and our measures: FID on seen and unseen pairs, and the share of pictures with both attributes right. DCFM's printed unseen FID of 11.41 and 9.29 are only a sanity check, because their architecture and FID details are not stated. Nothing here has been run.

### D1a. What DCFM claims, against what, and how it did

The authors' claim, in the abstract, is that DCFM substantially outperforms federated learning and mixture-of-experts baselines across image generation, robot planning and medical images. There are three steps to it. First, models trained separately in separate silos do not compose: they pick up false links between attributes, and their velocities do not fit together. Their toy shows it, with one missing combination that three baselines fail to produce. Second, making the attributes conditionally independent across the silos, without exchanging data, fixes this, in two ways: each client retrains against its peers, or one student copies them all. Third, it works in practice. On Coloured MNIST the score on combinations no client saw is an FID of 9 to 12, against 18 to 38 for the baselines, and on seen combinations DCFM is not best: the best baseline is slightly better. On robot planning the success rate on held-out moves is 53 to 55 percent, against 30. On chest X-rays the FID is similar and a utility score is higher, shown only as plot points, and the X-ray test holds out no combination: all 54 evaluated combinations are in the training data. What the claims do not say: every comparison is against federated or mixture-of-experts methods, and the table rows in our note include no model trained on pooled data, so we cannot tell how close DCFM gets to one. On Coloured MNIST our own pooled model scores 0.987 on unseen pairs. The number of samples behind each FID is not stated. The sampler, the guidance weights and the network architecture for Coloured MNIST are also not stated.

### Note on the proposal (design session, 9 December)

The design session parked the proposal as J5, behind J2, in the Friday options file. Its reason comes from the Langevin read on Coloured MNIST. With 20 Langevin steps the plain sum reaches 0.988 on seen pairs, the joint model's level, and 0.637 on unseen pairs, while the correction stays at 0.783 on seen pairs and falls to 0.473 on unseen pairs. So in DCFM's setting our strongest arm is likely the plain sum with Langevin steps, which needs no joint data and respects the silos by construction. Where the correction would be trained only matters if J2 or J3 show it helping on this benchmark. If J2 shows the plain sum approaching the joint model on unseen pairs, J5 becomes the plain sum with Langevin steps against a reimplemented DCFM, with our caveats on loss, architecture and FID sample counts kept.

### D11. Can our method be compared on DCFM's own experiments?

Partly. Their toy is two attributes with two values each, so four combinations, one of which, top right, never appears in the data. It is split across two nodes in two ways, evenly and skewed. Their baselines are described in their section 4: FedFlow averages the nodes' parameters, Decentralized Diffusion Models keeps one model per node with a router built from marginal label statistics, and Diffusion Federated Dataset keeps one model per node with energy-based routing. Each is also run with their local independence penalty. We could reimplement all of these on the toy in minutes, because it is two-dimensional, and run our method beside them. But we expect our correction to give no help there, by our own reasoning and not as a result. DCFM's reason for the baselines' failure is that the models do not treat the attributes as independent, and its penalty forces independence. Our correction does the opposite: it learns an interaction from the cells it has seen, and the missing cell is not among them. Their benchmarks are built so that the attributes are independent, which is where a learned correction has nothing true to learn. That fits our outside results, where the correction lost. It does not say our method is wrong on CLEVR, where touching is a real interaction. Coloured MNIST can be run too, and is parked as J5. Robot planning needs their environment, and the X-ray run is blocked by our scorer.

### D8c. Four methods, one term

This picture, drawn by the supervisor session from the two papers read in full, puts four methods on one line. The joint denoiser is the plain sum plus a term, delta, that the plain sum misses. CoInD and DCFM push delta to zero. CFGComposer estimates it from a joint model and adds it back. Ours learns it from a few joint scenes and adds it. CoInD trains one network, asked four ways, with a penalty only at the combinations it has seen. DCFM keeps each image's full labels inside its silos, uses the same network's own both-labels output in the penalty, and has no joint model or joint teacher. Its sampler, guidance and architecture are not stated in the paper. Neither CoInD nor DCFM uses the word interaction; it is our word for delta.

## How our best method works

### M1. The 32 steps, and why each choice sits where it does

A picture is made in 32 steps from pure noise. The first 16 steps decide the layout and the counts. From about step 15 the counts settle, and a small learned counter can read them reliably by step 22. So the choices sit where the evidence put them. The correction is applied twice per step. Where the two passes go does not matter: on 384 tuning cases, two at every step got 203 right, and three on steps 0 to 15, 8 to 23 or 16 to 31 got 207, 212 and 211. At step 14 and again at step 18 there is a repair. At step 22 we pick one of four tries by the counter's count. On steps 23 to 31 each expert's guess is pushed away from a weaker copy of itself. These placements came from probes and from registered screens whose bars were written before each run, not from theory. I did not re-read the screen for the second repair at step 18.

### M2. The layout input

The layout is not a picture of the objects. It is two maps of 64 by 64 pixels, one for red and one for blue, with a small bright dot at each object's centre. The centre is the mean of the object's visible pixels, taken from the renderer's object masks, and the dot is a bump 1.5 pixels wide. At sampling, each request is given the two maps of one training scene with the same count, picked by the request's seed through a fixed shuffle. The 728 held-out scenes are never used. So the layout is joint data used at sampling time. The maps go through one new 3 by 3 convolution and are added to the correction's first convolution. That convolution starts at zero, so the correction starts exactly as before. With it, blind counts rose from 600 to 617 with contact kept. But 250 of the 626 pictures, 0.40, are nearest to the training scene whose layout they were given, so the layout is followed and partly that scene's look with it. The joint model we compare with is given the same layout input.

### M3. The repair at step 14

At step 14 the sampler's guess of the clean picture is too blurry to count: only 10 percent of cases show their final counts there. So it looks ahead to the finished picture with a few quick steps, and reads that preview with a counter. If a colour has too few objects, a copy of that colour's median-size object is placed in free floor space nearest the others. If it has too many, the smallest is blanked. The noisy picture is shifted by the edit, which is the same as re-noising the edited guess with the noise the sampler already holds. The shift alone is mostly washed out, so the edited pixels are also held for 8 steps.

### M4. Autoguidance

Autoguidance pushes each expert's guess away from a weaker copy of itself: the guided guess is g plus w times the difference between the expert's guess d and the guide's guess g, with w 1.5. The guide is the same network stopped early, an early snapshot at one eighth of its training. We had to retrain the guides for our experts, because only the final snapshots were kept. We use it only on steps 23 to 31. Used on all steps it cut the realism score from 647 to 284, but missing objects rose from 11 to 51 and counts and contact dropped. Used on steps 16 to 31 there were still 43 missing objects. On steps 23 to 31 the realism score fell from 647 to 298, with missing objects at 13, counts within 1 and contact within 8.
