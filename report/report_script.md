# Script for the report, page by page

This goes with `NeuroBoruta_FracAtlas_report.pdf` (20 pages). Reading all of it aloud takes about 20 to 25 minutes.

For each page you get what to say and what to point at. Some pages also have a question your mentor may ask, with a short answer.

If you only have 10 minutes, use pages 1, 3, 7, 8, 9, 11, 12 and 15.

## Page 1. Title and summary

**Say:**

This report is about a method called NeuroBoruta. It chooses which features a model should use. The authors say it should look at two things: how accurate the model is, and how honest its confidence is. That second part is called calibration. On the FracAtlas fracture X-rays they report 92.29% F1 and a calibration error of 0.0435.

I wanted to know if the feature selection is really the reason for those numbers. My answer is no, and this page gives three reasons.

First, when I fine-tune one image model on our X-rays, with no feature selection at all, it already matches their F1. Second, calibration can be fixed with a very small step called temperature scaling. Third, when feature selection is tested fairly, my own selector gives the same score as using all the features.

My final model gets about 93.2% on ten splits that I never used while building it.

**Point at:** the three numbered reasons.

**They may ask:** What is ECE?
**Answer:** It measures how far the confidence is from the truth. If a model says "90% sure" many times, it should be right about 90% of those times. Lower is better.

## Page 2. What the paper leaves open

**Say:**

I also rebuilt the paper's own experiment. The best score I could reach was 85.59%, far below their 92.29%. So through the whole report I compare with their printed numbers, and I don't claim that I beat their method on the same splits.

I agree with some of their ideas. It makes sense to care about calibration, and adding noise to the shadow features is reasonable.

But the paper leaves some questions open. They never tried fine-tuning, and they never tried temperature scaling. They don't say clearly if the features were chosen again for every split. They also don't report how many fractures the model finds, and for a medical task that matters a lot.

**Point at:** the list in 2.2. These gaps are the reason for this study.

## Page 3. The pipeline, the backbones and the feature vectors

**Say:**

This picture shows my whole pipeline. Start on the left. One X-ray goes to five image models. The three blue ones were fine-tuned on our X-rays. The two grey ones are frozen, so they were never trained on our data.

Each model turns the X-ray into a list of numbers, which we call features. Then comes feature selection. It has a dashed line because it is optional, and I test with it and without it. After that, a small classifier reads the features, and at the end the five answers are averaged with equal weight.

Table 1 lists the five models. The paragraph under it explains how an X-ray becomes a list of numbers. A frozen model gives the numbers from just before its last layer. A fine-tuned model is first taught to find fractures, and then gives the 768 numbers just before its fracture output. Because a fine-tuned model has learned from our labels, it must only make numbers for X-rays it did not train on. That is why we need cross-fitting, on the next page.

**Point at:** Figure 1, from left to right, and then the paragraph about the feature vector.

**They may ask:** Why do the frozen models not need cross-fitting?
**Answer:** They never learned from our X-rays or labels, so they have nothing to memorise.

## Page 4. Training settings, cross-fitting, the head and UC-Boruta

**Say:**

Table 2 shows how I fine-tuned the models. ConvNeXt-Tiny 384 used lighter settings, because I trained it first.

Cross-fitting protects the fine-tuned models. I divide the X-rays into five folds, train on four and make features for the fifth. So no X-ray gets its features from a model that trained on it.

The head is the small classifier: three small neural networks and one logistic regression. I keep 20% of the training part aside to set the temperature and the threshold. The test part is only used for the score.

The ensemble is a simple equal average of the five models.

The last part is UC-Boruta, my own version of the selector. UC stands for Uncertainty-Calibrated, because it also looks at how honest the model's confidence is. A feature gets a hit when damaging it hurts the model more than 95% of the shadow features do.

**Point at:** Table 2, and then the bullet about the 95th percentile.

**They may ask:** Why did you drop RAD-DINO?
**Answer:** It was the weakest of the three frozen models in a quick check. It was trained on chest X-rays, and that didn't help with broken bones.

**They may ask:** Does the name UC-Boruta mean it gives better calibration?
**Answer:** No. It only says what the method looks at when it chooses features. In my tests it did not lower ECE compared with using all the features.

**They may ask:** Why the 95th percentile?
**Answer:** The single best shadow is often high by luck, so that bar is too strict. I chose 95 by hand, and then compared it with 80 and 50 on page 13. All three beat NeuroBoruta.

## Page 5. The binomial test, differences and research questions

**Say:**

After each of the 50 rounds, a binomial test checks if the number of hits could be luck. A useless feature gets a hit 5% of the time, so the test uses 0.05.

The final rule is lenient. A feature with no real value still has about a 46% chance to be kept. So I also tested a stricter version, and it did not score higher.

Table 3 compares the paper's setup with mine. The main differences are that I fine-tune the models, I calibrate the classifier, and I check for leakage.

Below it are the five research questions. I answer them one by one on page 15.

**Point at:** the bullet about p₀ = 0.05. My first version used 0.5 there. That was a bug, and it threw away almost every useful feature. Then point at the five research questions.

## Page 6. Data, splits, baselines and metrics

**Say:**

The data is FracAtlas, with 4,083 X-rays. Only 717 of them show a fracture, about 18%. This matters later, because a model can get a high F1 just by being good at normal X-rays.

I use the same plan as the paper: 30 random splits, 70% for training and 30% for testing. Every method gets the same splits, so the comparison is fair.

Besides the 30 splits, I used two extra checks. In the nested check, I choose the features again inside each split, so the test X-rays have no part in the choice. The fresh splits are ten new splits that I ran only after the pipeline was fixed.

I compare with NeuroBoruta, Boruta, RFE, and using all the features. They all get the same classifier.

**Point at:** the two extra checks: nested and fresh splits.

## Page 7. Leakage and the main results

**Say:**

Table 4 lists every way that test information could leak into training, and what I did to stop it or measure it.

Then come the main results, the most important part of the report. In Table 5, look at the two rows on fresh splits. With UC-Boruta I get 93.24%, and with all the features I get 93.25%. So the selection makes no difference. Both are above the paper's 92.29%, and the calibration error is about a third of theirs.

**Point at:** the second row of Table 4, and then the two "fresh" rows in Table 5.

**They may ask:** How do you know the five-fold features are safe?
**Answer:** I trained all the models again, from the start, inside five splits. That gave 92.88%. The normal way gave 92.85% on the same splits, so they agree.

**They may ask:** How did you get the p-value against 92.29?
**Answer:** With a one-sample t-test on my split scores. The paper gives only its average, so I can't compare split by split.

**They may ask:** The strict row says p = 0.12. Is that a problem?
**Answer:** That check has only five splits, so it is too small to prove a difference. I used it to look for leakage, and it found none.

## Page 8. Single models, and where the gain comes from

**Say:**

The paper uses one model and I use five, so Table 6 compares single models. My three fine-tuned models score between 92.1 and 92.4%. Their p-values are above 0.05, so I can't say they are better or worse than the paper. But their calibration error is about half.

So a single model matches the paper, and combining five models adds about one more point.

Figure 2 shows the story of the project from left to right. The dots are my scores, and the orange line is the paper's score. The last point on the right, 93.24%, is a little lower than the one before it. That is the fair score, with the features chosen inside each split. I trust that one the most.

**Point at:** the p-value column in Table 6, and then the last two points in Figure 2, 93.54 and 93.24. The gap shows the effect of choosing features only once.

**They may ask:** Why does step 2 show 92.37 in the figure and 92.36 in the table?
**Answer:** They are two runs of the same weighted average, one on my computer and one on Kaggle.

## Page 9. The steps in numbers, and calibration

**Say:**

Table 7 gives the same steps as numbers. The big jump is at the start. My rebuild of the paper's method gave 85.59%. Newer frozen models gave about 89%. Fine-tuning gave about 92%. After that, combining models added about one more point.

Figure 3 shows how honest the confidence is. The dashed line is perfect. The orange line is before temperature scaling and the blue line is after it. In both charts, the blue line is closer to the dashed line.

**Point at:** the rows for 85.59 and 92.29 in Table 7, and then the right chart in Figure 3.

**They may ask:** What does temperature scaling do?
**Answer:** It divides the model's raw score by one number. If the model is too sure, this makes it less sure. At a threshold of 0.5 it doesn't change the decisions, only the confidence.

## Page 10. Calibration in numbers, and Figure 4

**Say:**

Table 8 gives the numbers. On the paper's setup, as I rebuilt it, temperature scaling cuts the calibration error from 0.042 to 0.021. That step uses a single number, set on a small part of the training data. My five-model average is already at 0.019 before any scaling, and it goes down to 0.014 after it.

F1 is hard to picture, so Figure 4 counts X-rays. Each box shows how many X-rays were right or wrong, as an average over the 30 test parts.

**Point at:** the EfficientNetB0 + NeuroBoruta row in Table 8, and then the bottom-left box of each chart in Figure 4: those are the missed fractures.

## Page 11. Fractures found and missed, and the selectors compared

**Say:**

Table 9 gives sensitivity and specificity with their ranges. Under it, the counts are spelled out. One test part has about 215 fractures. My model finds 164 and misses 51. It also gives 31 false alarms. The paper's setup, as I rebuilt it, finds 142, misses 74 and gives 120 false alarms.

So mine is better, but it still misses about one fracture in four. It is not ready for a hospital, and I want to be open about that.

There is also a warning here. You can raise F1 by finding fewer fractures. So a paper that tunes its threshold should also report how many fractures it finds.

Then section 7.5 asks the main question: does the selection help? Table 10 compares the selectors on my features. UC-Boruta beats NeuroBoruta by 1.3 to 4.2 points. NeuroBoruta keeps only 19 to 41 features, and it scores lower than using all of them.

**Point at:** the sensitivity column in Table 9, and then the NeuroBoruta column in Table 10.

**They may ask:** Can you miss fewer fractures?
**Answer:** Yes, by lowering the threshold, but then there are more false alarms. I tested this in the final notebook, and it is not in the report yet.

## Page 12. The paper's backbones, and the fair test

**Say:**

Table 11 uses the paper's own backbones. There, UC-Boruta and NeuroBoruta mostly tie. Changing the classifier makes a bigger difference than changing the selector.

Table 12 is the fair test. When I choose features once, UC-Boruta looks better than using everything. When I choose them again inside each split, the gain is gone on the fresh splits: 93.24 against 93.25.

So UC-Boruta is a better selector than NeuroBoruta on modern features, but it doesn't beat using all the features.

**Point at:** the fresh splits column in Table 12.

**They may ask:** Why did choosing once give a higher score?
**Answer:** The features were chosen using X-rays that later came back in the test parts. The classifier never trained on them, but the choice of features had seen them. The effect is about 0.3 points. The evidence for it is not strong: p is 0.11 on the first ten splits and 0.049 on the fresh ones.

**They may ask:** Did you test the other selectors inside each split too?
**Answer:** No, only UC-Boruta. So I make that claim only for UC-Boruta.

## Page 13. Are my hand-picked settings important?

**Say:**

I set some numbers in UC-Boruta by hand, so it is fair to ask if I was just lucky.

First I changed the weights. I tried six other settings, and I fixed them before I saw any results. The score moved by at most 0.64 points, and UC-Boruta still beat NeuroBoruta on all three modern feature sets.

Then I changed the bar for a hit, from the 95th percentile to the 80th and the 50th. The score moved by less than 0.4 points.

So the result doesn't depend on my choices. It also suggests why UC-Boruta wins: it keeps enough features. The calibration part of its score doesn't seem to be the reason.

**Point at:** Table 13. Even the lowest UC-Boruta score is above NeuroBoruta in the first three rows.

**They may ask:** Is UC-Boruta slower?
**Answer:** No. On the same 256 features it took 6 to 29 minutes, and NeuroBoruta took 33 to 52. The two programs are written differently, so this is only a rough comparison.

## Page 14. Spread of the scores, and the rebuild

**Say:**

Each box in Figure 5 shows 30 scores, one for each split. The orange line is the paper's 92.29%.

The grey box on the left is my rebuild of the paper's method. None of its 30 scores reach the line. The single fine-tuned models sit around the line. Only the five-model average is clearly above it, in 28 of 30 splits.

Section 7.7 is about the rebuild. I followed the paper's description on all five backbones. My best score was 85.59%, and NeuroBoruta was not significantly better than plain Boruta on any of them.

**Point at:** the last box on the right, and then the grey box on the left.

**They may ask:** Why are the single models below the line here, when Table 6 says they match?
**Answer:** This chart uses a fixed threshold of 0.5. Table 6 uses a tuned threshold, which adds 0.2 to 0.3 points for these models.

## Page 15. Answers to the research questions, and the first limitations

**Say:**

Here I answer the questions from page 5.

Can a selector close the gap between frozen and fine-tuned models? No. Fine-tuning adds about 3 points, and no selector comes close to that.

Does selection fix calibration better than a standard step? No. Temperature scaling does more.

Does selection still help when it is tested fairly? For UC-Boruta, no.

Can I reach the paper's numbers without this kind of selection? Yes, with 93.25%.

Could I reproduce the paper's results? No. Some details are missing from the paper, and without the authors' code I can't say which one matters.

Then the limitations start. I want to be clear about the weak points. The biggest one is that I used only one dataset. I don't know how the model would do on X-rays from another hospital. I compare with the paper's printed numbers, because I couldn't reproduce them. My best result uses five models and theirs uses one, so I show my single models too. My fair checks used 10 splits and not 30, because each one takes hours to run.

**Point at:** RQ5, and then the first row of Table 16.

**They may ask:** Could the mistake be in your rebuild?
**Answer:** Yes, that is possible. I list every setting I had to guess on page 19. The next step would be to ask the authors for their code.

**They may ask:** What would you do next?
**Answer:** Test on a second X-ray dataset, for example MURA or GRAZPEDWRI-DX.

## Page 16. The other limitations, data and running time

**Say:**

The limitations table continues here. The fine-tuning settings were standard values that I set by hand and never tuned. So no test data shaped them, but other values might score higher. The weights in UC-Boruta were also set by hand, so I tested six other settings, and the result held.

Then comes the data. The dataset is public and has no patient names. The running times are next. Everything ran on free Kaggle machines.

**Point at:** the row about the fine-tuning settings.

**They may ask:** How did you choose the learning rate and the other training values?
**Answer:** They are common values for fine-tuning ConvNeXt. I set them before training and never tuned them.

## Page 17. Notebooks, and the start of the contributions

**Say:**

Table 19 shows which notebook made which part of the report. So if you doubt a number, you can find the notebook behind it.

There is also one final notebook that brings almost everything together. It calculates the results again from the saved features, and it loads the results that need many hours of computing.

**Point at:** Table 19.

## Page 18. Contributions, conclusion and the first appendix tables

**Say:**

Here is what this work adds. It separates the effect of the image model, the selector, the classifier and the calibration step. It shows that fine-tuning and a simple calibration step matter more than the selector. It shows why features should be chosen inside each split. And it reports a full attempt to reproduce the paper.

My conclusion is short. On FracAtlas, you can reach the accuracy and calibration in the paper without calibration-aware feature selection.

My advice for future work is to compare against a fine-tuned model, choose features inside each split, and report how many fractures are found.

Then the appendix starts. In each cell of Tables A1 and A2, my rebuild is on the left and the paper is on the right. My calibration errors are close to the paper's, even though my F1 is lower.

**Point at:** the conclusion, and then the EfficientNetB0 row in Table A1: 84.8 for mine and 92.3 for theirs.

## Page 19. The last appendix table and references

**Say:**

One big difference is in Table A3. My Boruta kept around 250 of the 256 features, and theirs kept around 50 to 80. So their Boruta was probably set up in a different way.

Under the table I list the settings I had to guess, because the paper doesn't give them. The references start after that.

**Point at:** the Boruta column in Table A3.

**They may ask:** What did agree with the paper?
**Answer:** RFE was the weakest selector on every backbone for me, and on four of five for them. The calibration errors were in the same range. NeuroBoruta kept a similar number of features on two of the backbones.

## Page 20. References

**Say:**

These are the last references. That is the end of the report. Thank you for going through it with me.

I'd like your advice on two things: should I test a second dataset next, and is this ready to turn into a conference paper?
