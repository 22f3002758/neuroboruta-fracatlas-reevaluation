"""Builds the mentor presentation. Run: python build_deck.py"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from PIL import Image
import re

HERE = Path(__file__).parent
FIG = HERE.parent / "report" / "figures"
OUT = HERE / "NeuroBoruta_FracAtlas_mentor_presentation.pptx"

NAVY, SLATE, WHITE, TINT = "1B2A3A", "4A5868", "FFFFFF", "EEF2F6"
TEAL, ORANGE, GREY, ICE, RED = "2A6F8F", "E07B39", "8A97A4", "D9E4EC", "B5462F"
HEAD, BODY = "Cambria", "Calibri"
rgb = lambda h: RGBColor.from_string(h)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
count = [0]

def new_slide(dark=False, notes=None):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(NAVY if dark else WHITE)
    count[0] += 1
    if not dark:
        text(s, str(count[0]), 12.3, 7.0, 0.6, 0.3, size=10, color=GREY, align=PP_ALIGN.RIGHT)
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s

def text(s, content, x, y, w, h, size=15, color=NAVY, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, bullets=False, space=8):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"): setattr(tf, m, Inches(0.05))
    paras = content if isinstance(content, list) else [content]
    for i, p_content in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if bullets:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.3))); pPr.set("indent", str(-Inches(0.3)))
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"}); pPr.append(bu)
            p.space_after = Pt(space)
        runs = p_content if isinstance(p_content, list) else [(p_content, {})]
        for r_text, opt in runs:
            r = p.add_run(); r.text = r_text; f = r.font
            f.size = Pt(opt.get("size", size)); f.bold = opt.get("bold", bold); f.italic = italic
            f.name = opt.get("font", font); f.color.rgb = rgb(opt.get("color", color))
            if "link" in opt: r.hyperlink.address = opt["link"]
    return tb

def shape(s, kind, x, y, w, h, fill):
    sh = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill); sh.line.fill.background(); sh.shadow.inherit = False
    if kind == MSO_SHAPE.ROUNDED_RECTANGLE: sh.adjustments[0] = min(0.12 / min(w, h), 0.5)
    return sh

card = lambda s, x, y, w, h, fill=TINT: shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill)
title = lambda s, t: text(s, t, 0.6, 0.35, 12.1, 0.9, size=30, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
heading = lambda s, t, x, y, w: text(s, t, x, y, w, 0.5, size=20, bold=True, font=HEAD, color=TEAL)

def stat(s, x, y, w, big, label, col=TEAL, bigsize=40):
    card(s, x, y, w, 2.0)
    text(s, big, x + 0.2, y + 0.2, w - 0.4, 0.95, size=bigsize, bold=True, font=HEAD, color=col)
    text(s, label, x + 0.2, y + 1.15, w - 0.4, 0.8, size=13, color=SLATE)

def image(s, name, x, y, w, alt):
    W, H = Image.open(FIG / name).size
    pic = s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), Inches(w), Inches(w * H / W))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return w * H / W

def table(s, rows, x, y, colw, rowh=0.5, size=13):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(colw)), Inches(rowh * len(rows))).table
    for j, cw in enumerate(colw): t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, val in enumerate(row):
            c = t.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = rgb(TEAL if i == 0 else (WHITE if i % 2 else TINT))
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            for m in ("margin_left", "margin_right"): setattr(c, m, Inches(0.08))
            c.margin_top = c.margin_bottom = Inches(0.03)
            p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val); r.font.size = Pt(size); r.font.name = BODY
            r.font.bold = i == 0; r.font.color.rgb = rgb(WHITE if i == 0 else NAVY)
    return t

# 1 Title
s = new_slide(dark=True, notes="Short version: we rebuilt NeuroBoruta and could not reach its numbers. Fine-tuning plus temperature scaling reaches them without calibration-aware selection.")
text(s, "Is calibration-aware feature selection needed?", 0.8, 1.6, 11.7, 1.8, size=40, bold=True, font=HEAD, color=WHITE, anchor=MSO_ANCHOR.BOTTOM)
text(s, "A re-evaluation of NeuroBoruta (Gharoun et al., IEEE TETCI 2025) on FracAtlas", 0.8, 3.6, 11.7, 0.6, size=20, color=ICE)
text(s, [[("Final notebook: ", {"color": ICE}), ("notebooks/18_fracatlas-our-pipeline.ipynb", {"color": ORANGE})]], 0.8, 4.6, 11.7, 0.5, size=18)
text(s, "Tarika Subhash Hedaoo", 0.8, 5.3, 11.7, 0.5, size=18, color=WHITE)
text(s, "Progress update for mentor review, 12 December 2026", 0.8, 5.8, 11.7, 0.5, size=14, color=GREY)

# 2 Question
s = new_slide(notes="NeuroBoruta credits its selector for the accuracy and calibration. We tested whether that is where they come from.")
title(s, "What the paper claims and what we tested")
card(s, 0.6, 1.5, 5.6, 5.2)
text(s, "92.29%  ·  ECE 0.0435", 0.85, 5.6, 5.1, 0.8, size=30, bold=True, font=HEAD, color=ORANGE)
heading(s, "The paper's claim", 0.85, 1.7, 5.1)
text(s, ["NeuroBoruta is Boruta with a small neural network, noisy shadow features, and hits counted on F1, Brier score or ECE",
         "Five frozen ImageNet backbones, 256 features each, 30 stratified 70/30 splits",
         "Reported on FracAtlas: 92.29% weighted F1 and ECE 0.0435 (EfficientNetB0)"], 0.85, 2.3, 5.1, 4.2, size=16, bullets=True, space=12)
heading(s, "Our questions", 6.8, 1.5, 5.9)
rq = ["Can a selector close the gap between frozen and fine-tuned features?",
      "Does calibration-aware selection lower ECE more than temperature scaling?",
      "Does it still help when selection is re-run inside each split?",
      "Can a pipeline without it reach 92.29% and 0.0435, also on unseen splits?",
      "Do the reported numbers reproduce?"]
for i, t in enumerate(rq):
    y = 2.2 + i * 0.9
    shape(s, MSO_SHAPE.OVAL, 6.8, y, 0.55, 0.55, TEAL)
    text(s, str(i + 1), 6.8, y, 0.55, 0.55, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, t, 7.55, y - 0.1, 5.2, 0.75, anchor=MSO_ANCHOR.MIDDLE)

# 3 Answer
s = new_slide(notes="Headline is the 5-model ensemble with nested selection. The same pipeline without selection scores the same, which is the main finding.")
title(s, "Short answer: fine-tuning and calibration do the work")
stat(s, 0.6, 1.6, 3.85, "93.24%", "Weighted F1 on 10 fresh splits (± 0.40), against the reported 92.29%")
stat(s, 4.75, 1.6, 3.85, "0.015", "ECE on the same splits, against the reported 0.0435")
stat(s, 8.9, 1.6, 3.85, "−0.01", "F1 points that nested UC-Boruta adds over all features on fresh splits (p = 1.0)", ORANGE)
text(s, ["A single fine-tuned ConvNeXt with no selection already matches 92.29% (92.13 to 92.42%, no significant difference) at about half the ECE",
         "Temperature scaling halves ECE on the paper's own setup, from 0.0424 to 0.0208",
         "Our rebuild of the paper's method peaked at 85.59%, so we compare with the reported numbers, not on the same splits"],
     0.7, 4.0, 12.0, 2.8, size=16, bullets=True, space=12)

# 4 Pipeline
s = new_slide(notes="Five backbones, cross-fitted so a fine-tuned model never scores an image it trained on. Selection is optional, and every selector feeds the same head.")
title(s, "Our pipeline")
image(s, "pipeline_diagram.png", 0.6, 1.6, 8.0, "Pipeline: five backbones, optional selection, temperature-scaled head, equal-weight ensemble")
card(s, 8.9, 1.6, 3.85, 4.2)
text(s, ["3 fine-tuned ConvNeXt models and 2 frozen ones (DINOv2, ConvNeXt-Base)",
         "Five-fold cross-fitting for the fine-tuned features",
         "Head: 3 MLPs and a logistic regression, with a temperature fitted on a 20% validation slice",
         "Equal-weight average of the 5 heads, no tuned weights",
         "UC-Boruta: our calibration-aware selector, built to test the idea fairly"], 9.1, 1.8, 3.45, 3.9, size=14, bullets=True)

# 5 Leakage
s = new_slide(notes="These controls are why we trust the headline. The fresh splits were run once, after the pipeline was frozen.")
title(s, "How we kept the evaluation honest")
table(s, [["Possible leak", "Control", "Result"],
          ["Fine-tuned features scored on training images", "Cross-fitting, then full re-training inside 5 splits", "92.88% strict vs 92.85% cross-fitted"],
          ["Features selected on data that overlaps test parts", "UC-Boruta re-run inside each split", "Selecting once inflated F1 by about 0.3 points"],
          ["Design choices tuned on the evaluation splits", "10 fresh splits, run once after freezing", "93.24% vs 93.37% on development splits"],
          ["Temperature or threshold fitted on test data", "Both fitted on a validation slice", "Test part used only for scoring"]],
      0.6, 1.6, [3.9, 4.2, 4.0], rowh=0.85, size=15)

# 6 Ablation
s = new_slide(notes="Fine-tuning is the biggest step. Selection steps looked useful at the time, but most of their gain disappears once selection is nested.")
title(s, "Where the gain comes from")
image(s, "ablation_chart.png", 0.6, 1.4, 7.9, "F1 and ECE at each development step against the reported values")
table(s, [["Step", "F1 %", "ECE"],
          ["Paper's method, our rebuild", "85.59", "0.038"],
          ["Frozen modern backbone", "89.2", "0.019"],
          ["Fine-tuned ConvNeXt-Tiny + RFE", "92.29", "0.0194"],
          ["3-model ensemble, UC-Boruta", "92.96", "0.0138"],
          ["5-model ensemble, selected once", "93.54", "0.0144"],
          ["Nested, fresh splits", "93.24", "0.0152"]],
      8.8, 1.6, [2.35, 0.8, 0.8], rowh=0.6, size=12)

# 7 Calibration
s = new_slide(notes="Calibration responds to the classifier much more than to which features it sees.")
title(s, "Calibration: a cheap fix beats the selector")
image(s, "reliability_diagrams.png", 0.6, 1.4, 8.0, "Reliability diagrams before and after temperature scaling")
stat(s, 8.95, 1.5, 3.8, "0.042 → 0.021", "ECE of EfficientNetB0 + NeuroBoruta before and after temperature scaling", bigsize=30)
text(s, ["NeuroBoruta and all features differ by at most 0.005 in ECE on that setup",
         "Our 5-head average is at 0.019 before any scaling"], 8.95, 3.8, 3.8, 2.8, size=15, bullets=True, space=12)

# 8 Selection
s = new_slide(notes="UC-Boruta does beat NeuroBoruta, but it does not beat all features once its selection is nested. We did not run the other selectors nested.")
title(s, "Does calibration-aware selection help?")
text(s, "Selected once, 30 splits (weighted F1 %, features kept)", 0.6, 1.4, 6.6, 0.4, bold=True, color=TEAL)
table(s, [["Feature set", "UC-Boruta", "NeuroBoruta", "All"],
          ["ConvNeXt-Tiny, fine-tuned", "92.41 (213)", "91.11 (28)", "92.16"],
          ["DINOv2, frozen", "89.40 (257)", "85.19 (19)", "89.17"],
          ["ConvNeXt-B, frozen", "89.79 (324)", "87.66 (41)", "89.23"]], 0.6, 1.9, [2.5, 1.5, 1.5, 1.0])
text(s, "Inside the 5-model ensemble", 7.6, 1.4, 5.1, 0.4, bold=True, color=TEAL)
table(s, [["Selection", "Dev splits", "Fresh splits"],
          ["Once, on a fixed split", "93.65", "93.54"],
          ["Re-run inside each split", "93.37", "93.24"],
          ["All features", "93.19", "93.25"]], 7.6, 1.9, [2.5, 1.3, 1.3])
card(s, 0.6, 4.4, 12.1, 1.9)
text(s, ["UC-Boruta beats NeuroBoruta by 1.3 to 4.2 points, mainly because it keeps enough features",
         "Its hand-picked weights (0.6 / 0.2 / 0.2) don't matter: 6 other settings move F1 by at most 0.64 points, and weighting by F1 alone scores higher than ECE alone on 3 of 4 feature sets",
         "Selecting once outside the splits added about 0.3 points of optimism (p = 0.049)"],
     0.85, 4.6, 11.6, 1.6, size=15, bullets=True)

# 9 Errors
s = new_slide(notes="Weighted F1 is dominated by the normal class, so we also report how many fractures are found.")
title(s, "What it means per test set of 1,225 X-rays")
h = image(s, "confusion_matrices.png", 1.2, 1.35, 10.9, "Mean confusion matrices: our ensemble at two thresholds and the paper's setup")
table(s, [["Of about 215 fractures", "Found", "Missed", "False alarms"],
          ["Our 5-model ensemble", "164", "51", "31"],
          ["Paper's setup, our rebuild", "142", "74", "120"]], 0.6, 1.35 + h + 0.2, [3.2, 1.4, 1.4, 1.6], rowh=0.38)
text(s, "We still miss about 1 fracture in 4.", 8.9, 1.35 + h + 0.3, 3.85, 0.9, size=16, italic=True, color=RED)

# 10 Replication
s = new_slide(notes="We rebuilt the method from the paper's description on all five backbones. Unstated details (Dense(256) training, Boruta settings, preprocessing, F1 averaging) may explain the gap.")
title(s, "Replicating the paper")
stat(s, 0.6, 1.6, 3.85, "85.59%", "Best score in our rebuild (BiT, all features)", ORANGE)
stat(s, 0.6, 3.9, 3.85, "92.29%", "Reported by the paper (EfficientNetB0 + NeuroBoruta)")
card(s, 4.8, 1.6, 7.95, 4.3)
text(s, ["NeuroBoruta was best on only one backbone (EfficientNetB0, by 0.5 points)",
         "It was not significantly better than plain Boruta on any of the five",
         "Making the shadows once, as the paper's Algorithm 2 does, changed results by under 1 point",
         "Our Boruta kept 241 to 252 features; the paper reports 46 to 82",
         "No code, splits or per-split scores were released, so we can't tell which detail matters"],
     5.05, 1.85, 7.45, 3.9, size=16, bullets=True, space=10)

# 11 Notebook
s = new_slide(notes="Notebook 18 reproduces every results table except the shadow percentile comparison, which is in notebook 5.")
title(s, "The final notebook reproduces our results")
card(s, 0.6, 1.5, 12.1, 1.1, NAVY)
text(s, [[("Notebook: ", {"bold": True, "color": WHITE}), ("notebooks/18_fracatlas-our-pipeline.ipynb", {"color": ORANGE})]], 0.85, 1.6, 11.6, 0.9, size=18, anchor=MSO_ANCHOR.MIDDLE)
stat(s, 0.6, 2.95, 3.85, "1,290", "Recomputed split results, all identical to the original runs")
stat(s, 4.75, 2.95, 3.85, "2.6 h", "Run time on a Kaggle CPU, internet off")
stat(s, 8.9, 2.95, 3.85, "15", "Earlier notebooks it loads results from (GPU and long jobs)")
text(s, ["Recomputes the cheap parts (heads, ensembles, nested selection) and loads the GPU results",
         "Ends with two checks: \"ALL NUMBERS MATCH THE PAPER'S RUNS\" and \"ALL RECOMPUTED TABLES MATCH THE ORIGINAL RUNS\"",
         "Run guide: notebooks/HOW_TO_RUN.md"],
     0.7, 5.2, 12.0, 1.7, size=15, bullets=True)

# 12 Close
s = new_slide(notes="Main limitations of the study.")
title(s, "Limitations")
card(s, 0.6, 1.5, 12.1, 4.3)
text(s, ["One dataset, no external test set",
         "We compare with reported numbers, not the paper's own splits",
         "Our headline is an ensemble and the paper's is a single model (single-model results are reported too)",
         "Nested and fresh checks use 10 splits each, not 30"], 0.9, 1.8, 11.5, 3.8, size=18, bullets=True, space=16)

# links: make the theme's hyperlink colour orange so it reads on navy and white
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
theme = prs.slide_master.part.part_related_by(RT.THEME)
xml = theme.blob.decode('utf-8')
xml = re.sub(r'(<a:hlink>\s*<a:srgbClr val=")[0-9A-Fa-f]{6}', r'\g<1>' + ORANGE, xml)
theme._blob = xml.encode('utf-8')
prs.save(OUT)
print("wrote", OUT)
