# Presentation script: re-evaluating NeuroBoruta on FracAtlas

About 15 minutes, a little over a minute per slide. The script tells the story behind each slide. Point at the numbers on screen when you need them instead of reading them out.

## Slide 1. Title

Thank you for making the time. This is an update on the NeuroBoruta work.

When we started, the plan was simple. We would reproduce the paper's FracAtlas result and then try to improve on it. The reproduction didn't go as planned, and that changed the question we ended up asking. So most of this talk is about one thing: does the feature selection step in NeuroBoruta actually do what the paper says it does?

The link at the bottom is the notebook that holds the whole study. I'll come back to it near the end.

## Slide 2. The claim and our questions

A quick reminder of the paper. Gharoun and colleagues took Boruta, which compares each feature against shuffled copies of the data, and made three changes. They swapped the random forest for a small neural network, added noise to the shuffled copies, and let a feature count as useful if removing it hurts calibration as well as accuracy.

Their argument is that a selector which pays attention to calibration gives you a model that is both accurate and confident in the right amount. On FracAtlas they report 92.29% weighted F1 and an ECE of 0.0435.

What made me suspicious is that the paper never tries the two obvious alternatives. It never fine-tunes the backbone, and it never applies a standard calibration fix like temperature scaling. If either of those gets you the same numbers, the selector isn't the reason for them. Those suspicions became the five questions on the right. Questions 1 to 3 test the selector directly, question 4 asks whether we can reach the paper's numbers without it, and question 5 is the plain reproduction.

## Slide 3. The short answer

I'll give you the conclusion first so the rest of the slides make sense.

On ten splits that we kept aside and never used while building the pipeline, we get about 93.2% F1 and an ECE of about 0.015. Both beat what the paper reports. The number I'd like you to remember is the orange one. When the selection is done properly, inside each training split, it adds essentially nothing over just using all the features.

Two other results back this up. A single fine-tuned ConvNeXt, with no selection at all, already lands on the paper's F1, within a couple of tenths of a point either way, and its calibration error is about half the paper's. And temperature scaling, which is one parameter fitted on a validation slice, halves ECE on the paper's own setup.

I should say upfront that we compare with the paper's reported numbers. Our own rebuild of their method came out well below them, and I'll explain that on slide 10.

## Slide 4. Our pipeline

This is what we built. Each X-ray goes through five backbones. The three blue ones are ConvNeXt models that we fine-tuned on FracAtlas, and the two grey ones, DINOv2 and a larger ConvNeXt, are frozen.

The fine-tuned models raise a risk. If a model was trained on an image, it will be overconfident about that image, and any score built on it is inflated. To avoid this we used cross-fitting: the data is cut into five folds, and every image gets its features from a model that never saw it.

After that, every feature set goes into the same small head and gets its own temperature. The five outputs are then simply averaged with equal weights, so there are no ensemble weights we could have tuned to the test data.

The feature selection boxes are dashed because they're optional. UC-Boruta is the calibration-aware selector we wrote to test the paper's idea on our features. We built it to give the idea a fair chance.

## Slide 5. Keeping the evaluation honest

I spent a lot of time on this slide's contents, because each row is a way the result could have been fooled.

The first worry was the cross-fitting itself. So for five splits we threw it away and re-trained every model from scratch inside the split. The score barely moved, 92.88 against 92.85.

The second row is the one that turned out to matter. Early on, we ran the selector once and then reused its choice across all the evaluation splits. Those splits overlap with the data the selector saw, and that alone inflated F1 by about a third of a point.

The third row is protection against fooling ourselves. After many rounds of design decisions on the same splits, we froze the pipeline and ran it once on ten new splits. The result held up.

## Slide 6. Where the gain comes from

This chart is the development history, step by step, with the paper's numbers as the orange dashed line.

The two rows at the top of the table give the context. Our rebuild of the paper's method reached about 85.6%, and a modern frozen backbone with our head reached about 89. The jump to 92 comes from fine-tuning. Fine-tuning gave us more than any other single change in the whole project.

Ensembling gave us roughly another point and brought ECE down from around 0.02 to 0.014.

Steps 3 and 5, where selection was added, looked like real gains at the time. They were measured with the selector run once, outside the splits. The last point on the right is the same pipeline done cleanly on fresh splits, and you can see it comes back down.

## Slide 7. Calibration

These are reliability diagrams. A perfectly calibrated model sits on the dashed diagonal: when it says 80%, it's right 80% of the time. Orange is before temperature scaling and blue is after.

The right panel is the paper's own setup, EfficientNetB0 with NeuroBoruta, as we rebuilt it. Before scaling it is a little overconfident. One temperature pulls it onto the diagonal and halves the error.

For comparison, NeuroBoruta and using all the features differ by at most 0.005 on that same setup. So if you care about calibration, temperature scaling does about four times more than NeuroBoruta's selection does, and it costs almost nothing.

Our ensemble, on the left, is already well calibrated before scaling. Averaging five heads does most of that work.

## Slide 8. Does calibration-aware selection help?

I want to be fair to the idea here, because part of the answer is yes.

The left table is the comparison the paper would make, with every selector run once. Our UC-Boruta beats NeuroBoruta on all three feature sets, by up to four points on DINOv2. The numbers in brackets explain most of it. NeuroBoruta keeps only 19 to 41 features out of several hundred, and it throws away information the classifier needed.

The right table is where the picture changes. Inside the ensemble, the selector looks best when it runs once. When we re-run it inside each split, which is the honest version, it ties with using all the features.

We also checked whether my hand-picked weights for UC-Boruta were doing the work. We tried six other settings, fixed before we looked at any results. F1 moved by at most 0.64 points, and weighting by F1 alone scored higher than weighting by ECE alone on three of the four feature sets. That suggests UC-Boruta wins over NeuroBoruta because it keeps enough features, and the calibration part of its score isn't what helps.

## Slide 9. What it means in X-rays

Weighted F1 can look good on this dataset even when a model is missing fractures, because only about 18% of the images are fractured. So here are the counts.

In a typical test set of 1,225 X-rays there are about 215 fractures. Our ensemble finds 164 of them and raises 31 false alarms. The paper's setup, as we rebuilt it, finds 142 and raises 120 false alarms.

That's a clear improvement, but I don't want to oversell it. We still miss about one fracture in four, which wouldn't be acceptable in a clinic. I'd present this as a study about methodology and keep any clinical claims out of it.

## Slide 10. Replicating the paper

This is the part that didn't work, and it's why we compare with the reported numbers.

We rebuilt the paper's experiment on all five of its backbones, following the description as closely as we could. Our best result was 85.6%, more than six points short of 92.29. NeuroBoruta wasn't clearly better than plain Boruta on any backbone. We also tried the paper's own variant of the shadow features, and that changed results by less than a point.

There are details the paper doesn't give: how the extra Dense layer was trained, how Boruta was configured, the image preprocessing, and how F1 was averaged. One sign that something differs is that our Boruta kept around 250 features where theirs kept 46 to 82. Without their code we can't tell which of these explains the gap, so the paper says this openly and doesn't claim we beat NeuroBoruta on the same splits.

## Slide 11. The final notebook

Almost every result in the paper can be checked from this one notebook on Kaggle. The exception is one small table, the test of UC-Boruta's 95% cutoff against 80% and 50%, which is in notebook 5.

The fine-tuning and some of the selection runs took many GPU hours, so the notebook doesn't redo those. It loads their saved results from fifteen earlier notebooks. Everything that's cheap to compute, like the heads, the ensembles and the nested selection, it recomputes from scratch. That's 1,290 split results, and every one came out identical to the original runs. The whole thing takes about two and a half hours on a CPU.

When it finishes, it prints two lines confirming that the numbers match the paper and the original runs. If you open it, those two lines at the end are the quickest check.

The notebook is still private on my account, so I'll need to share it with you or make it public before you can open the link.

## Slide 12. Limitations

To close, the main limitations.

All of this is on one dataset, and we have no external test set, so we can't say how it would hold up on X-rays from a different hospital or scanner. We compare against the paper's reported numbers, not against their method on the same splits, for the reasons on slide 10. Our headline is an ensemble while theirs is a single model, which is why the single-model results are in the paper too. And the nested and fresh checks use ten splits each, not thirty, because each one is expensive to run. They agree with each other and with the thirty-split runs, which gives me some confidence.

That's everything. I'd be glad to hear your thoughts.
