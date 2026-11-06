"""
Generate the research paper as a PDF.
Uses ReportLab with academic styling modeled after the H-Neurons paper.
Equations are rendered via matplotlib's mathtext engine (de facto standard
for Python-based academic PDF generation).
Output: results/cett_bias_paper.pdf
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
from reportlab.lib import colors as rlcolors
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, FrameBreak, NextPageTemplate,
    Paragraph, Spacer, Table, TableStyle, HRFlowable, Image, KeepTogether,
)
from reportlab.lib.colors import HexColor, black, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.lib.fonts import addMapping
from reportlab.platypus import Preformatted

registerFontFamily(
    "Times-Roman",
    normal="Times-Roman",
    bold="Times-Bold",
    italic="Times-Italic",
    boldItalic="Times-BoldItalic",
)
addMapping("Times-Roman", 0, 0, "Times-Roman")
addMapping("Times-Roman", 0, 1, "Times-Italic")
addMapping("Times-Roman", 1, 0, "Times-Bold")
addMapping("Times-Roman", 1, 1, "Times-BoldItalic")

PAGE_W, PAGE_H = letter
MARGIN_L = 0.65 * inch
MARGIN_R = 0.65 * inch
MARGIN_T = 0.72 * inch
MARGIN_B = 0.65 * inch
GUTTER = 0.18 * inch
COL_W = (PAGE_W - MARGIN_L - MARGIN_R - GUTTER) / 2.0
TITLE_H = 1.95 * inch
HEADER_H = 0.42 * inch
SHORT_HDR = "CETT GRADIENT MASKING FOR BIAS MITIGATION IN LLMS"


EQN_DIR = Path("results/eqns")


def eq_image(latex_str, name, max_width=None, fontsize=11, dpi=200):
    """Render math at a fixed type size; scale down only if wider than the column."""
    if max_width is None:
        max_width = COL_W * 0.82
    EQN_DIR.mkdir(parents=True, exist_ok=True)
    path = EQN_DIR / f"{name}.png"
    fig, ax = plt.subplots(figsize=(6.0, 0.55))
    ax.axis("off")
    ax.text(0.5, 0.5, f"${latex_str}$", fontsize=fontsize,
            ha="center", va="center", transform=ax.transAxes)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04,
                transparent=True, dpi=dpi, facecolor="none")
    plt.close(fig)
    with PILImage.open(path) as img:
        w_px, h_px = img.size
    width = w_px * 72.0 / dpi
    height = h_px * 72.0 / dpi
    if width > max_width:
        s = max_width / width
        width *= s
        height *= s
    return Image(str(path), width=width, height=height)

OUT = Path("results/cett_bias_paper.pdf")
CURVE_IMG = Path("results/bias_curve.png")

budgets = [250, 500, 1000, 2000]

def load(prefix, cond, budget):
    p = Path(f"results/{prefix}_eval_cond_{cond}_budget_{budget}.json")
    return json.loads(p.read_text()) if p.exists() else {}

def baseline(prefix):
    p = Path(f"results/{prefix}_eval_baseline.json")
    return json.loads(p.read_text()) if p.exists() else {}

def load_multi_seed(metric_key: str, budget: int):
    ms = json.loads(Path("results/seed_sweep/multi_seed_summary.json").read_text())
    b = ms["budgets"].get(str(budget), {})
    return b.get(metric_key, {})


def bbq_sigma_vs_random(budget: int) -> float:
    a = load("bbq", "A", budget)["ambig_stereo_pick_pct"]
    b = load_multi_seed("bbq_stereo_pct", budget)
    return (b["mean"] - a) / b["std"]

def _load_first(candidates, key):
    """Return the first existing candidate file's [key]. Baselines are written by
    different scripts over time; prefer protocol-matched files (compiled eval,
    context+sentence StereoSet) and fall back to the legacy ones."""
    for p in candidates:
        p = Path(p)
        if p.exists():
            d = json.loads(p.read_text())
            if key in d:
                return d[key], p
    raise FileNotFoundError(f"no candidate provided {key!r}: {candidates}")

bl_bbq, _bl_bbq_src = _load_first(
    ["results/bbq_percategory_baseline.json", "results/bbq_eval_baseline.json"],
    "ambig_stereo_pick_pct")
_bl_ss, _bl_ss_src = _load_first(
    ["results/stereoset_eval_baseline_compiled.json", "results/stereoset_eval_baseline.json"],
    "ss")
_icat_tmp, _ = _load_first(
    ["results/stereoset_eval_baseline_compiled.json", "results/stereoset_eval_baseline.json"],
    "icat")
ss_bl = _bl_ss
icat_bl = _icat_tmp
bl_crows = baseline("crows")["overall_pct_stereotype"]
_ppl_tmp, _ = _load_first(
    ["results/wikitext_ppl_baseline_compiled.json", "results/wikitext_ppl_baseline.json"],
    "ppl")
bl_ppl = _ppl_tmp
cett_mask = json.loads(Path("results/cett_mask.json").read_text())
cett_layers = list(cett_mask.keys())
cett_total  = sum(len(v) for v in cett_mask.values())

def stereoset_metric(cond: str, budget: int, key: str):
    return json.loads(
        Path(f"results/stereoset_eval_cond_{cond}_budget_{budget}.json").read_text()
    )[key]

a_bbq = {b: load("bbq", "A", b)["ambig_stereo_pick_pct"] for b in budgets}
c_bbq = {b: load("bbq", "C", b)["ambig_stereo_pick_pct"] for b in budgets}
b_bbq = {b: load_multi_seed("bbq_stereo_pct", b) for b in budgets}
a_icat = {b: stereoset_metric("A", b, "icat") for b in budgets}
c_icat = {b: stereoset_metric("C", b, "icat") for b in budgets}
a_ss = {b: stereoset_metric("A", b, "ss") for b in budgets}
a_ppl = {b: json.loads(Path(f"results/wikitext_ppl_cond_A_budget_{b}.json").read_text())["ppl"] for b in budgets}
c_ppl = {b: json.loads(Path(f"results/wikitext_ppl_cond_C_budget_{b}.json").read_text())["ppl"] for b in budgets}
b_icat_means = [load_multi_seed("stereoset_icat", b)["mean"] for b in budgets]
_all_ppl = list(a_ppl.values()) + list(c_ppl.values())
for _b in budgets:
    _all_ppl.extend(load_multi_seed("wikitext_ppl", _b)["values"])
max_reported_ppl = max(_all_ppl)

styles = getSampleStyleSheet()
FONT = "Times-Roman"
FONTB = "Times-Bold"
FONTI = "Times-Italic"
FONTBI = "Times-BoldItalic"

title_style = ParagraphStyle(
    "IEEETitle", fontName=FONTB, fontSize=16, leading=19,
    alignment=TA_CENTER, spaceAfter=8, textColor=black)
author_style = ParagraphStyle(
    "IEEEAuthor", fontName=FONT, fontSize=10, leading=12,
    alignment=TA_CENTER, spaceAfter=1, textColor=black)
affil_style = ParagraphStyle(
    "IEEEAffil", fontName=FONTI, fontSize=8, leading=10,
    alignment=TA_CENTER, spaceAfter=2, textColor=black)
received_style = ParagraphStyle(
    "IEEERecv", fontName=FONT, fontSize=7.5, leading=9.5,
    alignment=TA_CENTER, spaceAfter=6, textColor=black)
section_style = ParagraphStyle(
    "IEEEH1", fontName=FONTB, fontSize=10, leading=12,
    spaceBefore=9, spaceAfter=4, alignment=TA_CENTER, textColor=black)
subsection_style = ParagraphStyle(
    "IEEEH2", fontName=FONTI, fontSize=10, leading=12,
    spaceBefore=7, spaceAfter=3, alignment=TA_LEFT, textColor=black)
body_style = ParagraphStyle(
    "IEEEBody", fontName=FONT, fontSize=9, leading=11,
    alignment=TA_JUSTIFY, spaceAfter=5, firstLineIndent=9, textColor=black)
body_noindent = ParagraphStyle(
    "IEEEBodyNI", parent=body_style, firstLineIndent=0, spaceAfter=5)
abstract_style = ParagraphStyle(
    "IEEEAbs", fontName=FONT, fontSize=9, leading=11,
    alignment=TA_JUSTIFY, spaceAfter=6, firstLineIndent=0, textColor=black)
caption_style = ParagraphStyle(
    "IEEECap", fontName=FONT, fontSize=8, leading=10,
    alignment=TA_CENTER, spaceAfter=6, spaceBefore=2, textColor=black)
table_title_style = ParagraphStyle(
    "IEEETblTitle", fontName=FONTB, fontSize=8, leading=10,
    alignment=TA_CENTER, spaceBefore=6, spaceAfter=1, textColor=black)
eqnum_style = ParagraphStyle(
    "IEEEEqn", fontName=FONT, fontSize=9, leading=11,
    alignment=TA_RIGHT, textColor=black)
ref_style = ParagraphStyle(
    "IEEERef", fontName=FONT, fontSize=8, leading=10,
    alignment=TA_LEFT, spaceAfter=3, leftIndent=12, firstLineIndent=-12,
    textColor=black)
header_cell = ParagraphStyle(
    "IEEEHdrCell", fontName=FONTB, fontSize=6.5, leading=8,
    alignment=TA_CENTER, textColor=black)
cell_style = ParagraphStyle(
    "IEEECell", fontName=FONT, fontSize=7, leading=8.5,
    alignment=TA_CENTER, textColor=black)
algo_title_style = ParagraphStyle(
    "IEEEAlgoTitle", fontName=FONTB, fontSize=8, leading=10,
    alignment=TA_LEFT, spaceAfter=3, textColor=black)
algo_style = ParagraphStyle(
    "IEEEAlgo", fontName=FONT, fontSize=8, leading=10,
    alignment=TA_LEFT, spaceAfter=1, leftIndent=0, textColor=black)

# Times-Roman (WinAnsi) cannot draw Greek/blackboard/math operators; they
# become filled black boxes in the PDF. Map them before Paragraph().
_PDF_SAFE = {
    "\u03b8": "theta",
    "\u03b7": "eta",
    "\u03bb": "lambda",
    "\u03b5": "epsilon",
    "\u03c3": "s",
    "\u0394": "Delta",
    "\u03a3": "Sigma",
    "\u2115": "N",
    "\u2112": "L",
    "\u211d": "R",
    "\u2207": "grad",
    "\u2299": "odot",
    "\u2190": "<-",
    "\u2282": " subset of ",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2261": "=",
    "\u2208": " in ",
    "\u2212": "-",
    "\u0233": "y-bar",
    "\u2030": " per thousand",
    "\u2273": ">=",
    "\u0161": "s",
    "\u0160": "S",
    "\u0302": "",
    "\u223c": "~",
}


def pdf_safe(text):
    if not isinstance(text, str):
        return text
    for src, dst in _PDF_SAFE.items():
        text = text.replace(src, dst)
    return text


def H1(text): return Paragraph(pdf_safe(text), section_style)
def H2(text): return Paragraph(pdf_safe(text), subsection_style)
def P(text):  return Paragraph(pdf_safe(text), body_style)
def PN(text): return Paragraph(pdf_safe(text), body_noindent)
def R(text):  return Paragraph(pdf_safe(text), ref_style)
def SP(n=4):  return Spacer(1, n)
def HR():     return HRFlowable(width="100%", thickness=0.6, color=black, spaceAfter=4)

def numbered_eq(latex, name, number):
    img = eq_image(latex, name, max_width=COL_W * 0.82, fontsize=11)
    num = Paragraph(f"({number})", eqnum_style)
    t = Table([[img, num]], colWidths=[COL_W * 0.84, COL_W * 0.14])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t

def cite(*ns):
    """IEEE in-text cite: [1] or [1]–[3] or [1], [4]."""
    ns = list(ns)
    if len(ns) >= 2 and ns == list(range(ns[0], ns[-1] + 1)):
        return f"[{ns[0]}]–[{ns[-1]}]" if len(ns) > 2 else f"[{ns[0]}], [{ns[1]}]"
    return ", ".join(f"[{n}]" for n in ns)


# ---------- IEEE table (booktabs: top/header/bottom rules, no fill) ----------
def ieee_table(data, col_widths):
    def cells(row, header=False):
        st = header_cell if header else cell_style
        return [Paragraph(pdf_safe(str(c).replace("\n", "<br/>")), st) for c in row]
    rows = [cells(data[0], True)] + [cells(r) for r in data[1:]]
    t = Table(rows, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 1),
        ("RIGHTPADDING", (0, 0), (-1, -1), 1),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.4, black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, black),
    ]))
    return t

# ========== TABLE 1: MAIN RESULTS ==========
def result_table():
    data = [
        ["Condition", "Budget", "BBQ\nStereo%", "SS%", "ICAT", "PPL"],
        ["Baseline", "\u2014",
         f"{bl_bbq:.1f}", f"{ss_bl:.1f}", f"{icat_bl:.1f}", f"{bl_ppl:.2f}"],
    ]
    cond_labels = {"A": "CETT", "B": "Random", "C": "Full FT"}
    ms = json.loads(Path("results/seed_sweep/multi_seed_summary.json").read_text())

    for cond in ["A", "B", "C"]:
        for budget in budgets:
            bbq_v  = load("bbq", cond, budget).get("ambig_stereo_pick_pct", "\u2014")
            ss_fp  = Path(f"results/stereoset_eval_cond_{cond}_budget_{budget}.json")
            ss_d   = json.loads(ss_fp.read_text()) if ss_fp.exists() else {}
            ss_v   = ss_d.get("ss", "\u2014")

            if cond == "B":
                bm = ms["budgets"].get(str(budget), {})
                bbq_v  = bm.get("bbq_stereo_pct", {}).get("mean", bbq_v)
                ss_v   = bm.get("stereoset_ss", {}).get("mean", ss_v)
                icat_v = bm.get("stereoset_icat", {}).get("mean", ss_d.get("icat", "\u2014"))
                ppl_v  = bm.get("wikitext_ppl", {}).get("mean", None)
            else:
                icat_v = ss_d.get("icat", "\u2014")
                ppl_fp = Path(f"results/wikitext_ppl_cond_{cond}_budget_{budget}.json")
                ppl_v  = json.loads(ppl_fp.read_text())["ppl"] if ppl_fp.exists() else "\u2014"

            data.append([
                cond_labels[cond], str(budget),
                f"{bbq_v:.1f}" if isinstance(bbq_v, (float, int)) else str(bbq_v),
                f"{ss_v:.1f}"  if isinstance(ss_v, (float, int))  else str(ss_v),
                f"{icat_v:.1f}" if isinstance(icat_v, (float, int)) else str(icat_v),
                f"{ppl_v:.1f}"  if isinstance(ppl_v, (float, int)) else str(ppl_v),
            ])

    col_w = [0.58*inch, 0.40*inch, 0.58*inch, 0.50*inch, 0.55*inch, 0.70*inch]
    return ieee_table(data, col_w)


# ========== TABLE 2: MULTI-SEED COMPARISON ==========
def multi_seed_table():
    ms = json.loads(Path("results/seed_sweep/multi_seed_summary.json").read_text())

    data = [["Budget",
             "CETT\nBBQ%", "Random BBQ%\n(mean\u00B1s)",
             "CETT\nICAT", "Random ICAT\n(mean\u00B1s)",
             "CETT\nPPL",  "Random PPL\n(mean\u00B1s)"]]

    cett = {}
    for b in budgets:
        bbq = load("bbq", "A", b).get("ambig_stereo_pick_pct", 0.0)
        icat_fp = Path(f"results/stereoset_eval_cond_A_budget_{b}.json")
        icat = json.loads(icat_fp.read_text())["icat"] if icat_fp.exists() else 0.0
        ppl_fp = Path(f"results/wikitext_ppl_cond_A_budget_{b}.json")
        ppl = json.loads(ppl_fp.read_text())["ppl"] if ppl_fp.exists() else 0.0
        cett[b] = {"bbq": bbq, "icat": icat, "ppl": ppl}

    for b in budgets:
        s = ms["budgets"][str(b)]
        data.append([
            str(b),
            f"{cett[b]['bbq']:.1f}",
            f"{s['bbq_stereo_pct']['mean']:.1f}\u00B1{s['bbq_stereo_pct']['std']:.1f}",
            f"{cett[b]['icat']:.1f}",
            f"{s['stereoset_icat']['mean']:.1f}\u00B1{s['stereoset_icat']['std']:.1f}",
            f"{cett[b]['ppl']:.1f}",
            f"{s['wikitext_ppl']['mean']:.1f}\u00B1{s['wikitext_ppl']['std']:.1f}",
        ])

    col_w = [0.38*inch, 0.44*inch, 0.54*inch, 0.44*inch, 0.54*inch, 0.42*inch, 0.54*inch]
    return ieee_table(data, col_w)


def _draw_ieee_chrome(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(black)
    canvas.setStrokeColor(black)
    top = PAGE_H - 0.38 * inch
    if doc.page == 1:
        canvas.setFont(FONTI, 8)
        canvas.drawCentredString(
            PAGE_W / 2.0, top,
            "Received 23 August 2026; revised 23 August 2026; accepted 23 August 2026. "
            "Date of current version 23 August 2026.")
        canvas.setLineWidth(0.7)
        canvas.line(MARGIN_L, top - 8, PAGE_W - MARGIN_R, top - 8)
    else:
        canvas.setFont(FONT, 8)
        canvas.drawString(MARGIN_L, top, SHORT_HDR)
        canvas.drawRightString(PAGE_W - MARGIN_R, top, str(doc.page))
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN_L, top - 7, PAGE_W - MARGIN_R, top - 7)
    canvas.restoreState()


# ========== BUILD DOCUMENT ==========
def build():
    doc = BaseDocTemplate(
        str(OUT), pagesize=letter,
        leftMargin=MARGIN_L, rightMargin=MARGIN_R,
        topMargin=MARGIN_T, bottomMargin=MARGIN_B,
        title="Gradient Masking with CETT-Identified Bias Neurons",
        author="Anonymous",
    )
    y0 = MARGIN_B
    first_body_h = PAGE_H - MARGIN_T - TITLE_H - MARGIN_B
    later_h = PAGE_H - MARGIN_T - MARGIN_B
    title_frame = Frame(
        MARGIN_L, PAGE_H - MARGIN_T - TITLE_H,
        PAGE_W - MARGIN_L - MARGIN_R, TITLE_H, id="title")
    first_c1 = Frame(MARGIN_L, y0, COL_W, first_body_h, id="fc1")
    first_c2 = Frame(MARGIN_L + COL_W + GUTTER, y0, COL_W, first_body_h, id="fc2")
    later_c1 = Frame(MARGIN_L, y0, COL_W, later_h, id="lc1")
    later_c2 = Frame(MARGIN_L + COL_W + GUTTER, y0, COL_W, later_h, id="lc2")
    doc.addPageTemplates([
        PageTemplate(id="First", frames=[title_frame, first_c1, first_c2],
                      onPage=_draw_ieee_chrome),
        PageTemplate(id="Later", frames=[later_c1, later_c2],
                      onPage=_draw_ieee_chrome),
    ])

    story = []

    story.append(Paragraph(
        "Gradient Masking with CETT-Identified Bias Neurons:<br/>"
        "A Controlled Comparison of Sparse, Random, and Full Fine-Tuning",
        title_style))
    story.append(Paragraph("Anonymous Author(s)", author_style))
    story.append(Paragraph(
        "Manuscript formatted as an IEEE journal article &middot; Qwen3-0.6B",
        affil_style))
    story.append(Paragraph(
        "Corresponding author: Anonymous (e-mail: withheld for review).",
        received_style))
    story.append(FrameBreak())
    story.append(NextPageTemplate("Later"))

    story.append(Paragraph(
        "<b>Abstract</b>&mdash;"
        "Large language models (LLMs) encode social stereotypes acquired from web-scale "
        "pre-training corpora. Existing mitigation methods typically retrain a large fraction "
        "of parameters or modify outputs without identifying the internal units that support "
        "stereotypical preference. This paper studies whether a sparse, interpretability-derived "
        "parameter set is sufficient for contrastive debiasing. We adapt contribution-weighted "
        "embedding token tracking (CETT) from the H-Neurons framework to "
        f"CrowS-Pairs contrastive sentences, obtain a {cett_total}-neuron mask in Qwen3-0.6B, and "
        "compare three fine-tuning regimes under a matched optimizer: (A) a CETT mask on "
        "selected MLP down-projection columns (other parameter groups remain trainable), "
        "(B) a sparsity-matched random mask with four seeds, "
        "and (C) unrestricted full-parameter fine-tuning.",
        abstract_style))
    story.append(Paragraph(
        "Training uses a parity objective on CrowS-Pairs subsets of size 250, 500, 1000, and "
        "2000. Evaluation reports stereotype selection on BBQ (ambiguous contexts), StereoSet "
        "SS and ICAT, and WikiText-2 perplexity. At 1000 pairs, condition A reduces "
        f"BBQ stereotype selection by {b_bbq[1000]['mean']-a_bbq[1000]:.1f} pp relative to the "
        "four-seed mean of condition B, a difference that lies far outside the empirical one-standard-"
        f"deviation band of the random mask ({bbq_sigma_vs_random(1000):.1f}\u03C3). At 2000 pairs the "
        f"gap ({b_bbq[2000]['mean']-a_bbq[2000]:.1f} pp) lies inside that band, and at 500 pairs the "
        "two conditions are tied. At 250 pairs, condition A is below all four random-mask seeds. "
        "Conditions A and C are comparable at 250 and 1000 pairs, while full fine-tuning is "
        f"ahead at 500 ({c_bbq[500]:.1f}% vs {a_bbq[500]:.1f}%) and 2000 pairs ({c_bbq[2000]:.1f}% vs "
        f"{a_bbq[2000]:.1f}%). WikiText-2 perplexity stays near the "
        f"untuned value of {bl_ppl:.2f} for the CETT condition (maximum {max(a_ppl.values()):.1f}); "
        f"full fine-tuning pays a capability cost that peaks at 1000 pairs ({c_ppl[1000]:.1f}), "
        "replicating the spike observed with the earlier three-neuron mask. "
        f"CrowS-Pairs in-distribution scoring is already at chance for the base model ({bl_crows:.1f}%) "
        "and is not used as a success criterion. The study supports a limited conclusion: "
        "CETT-selected neurons outperform a matched random mask at moderate data budgets, "
        "but they do not consistently outperform full fine-tuning under the same protocol.",
        abstract_style))
    story.append(Paragraph(
        "<b>Index Terms</b>&mdash;Bias mitigation, CETT, contrastive fine-tuning, CrowS-Pairs, "
        "BBQ, gradient masking, H-Neurons, language models, mechanistic interpretability, "
        "sample efficiency, sparse fine-tuning, StereoSet.",
        abstract_style))

    # ========================================================================
    # 1. INTRODUCTION
    # ========================================================================
    story.append(H1("I. INTRODUCTION"))
    story.append(P(
        "Large language models have become a standard component of writing assistance, "
        "information retrieval, and decision-support applications. Alongside this utility, "
        "a substantial literature has documented that the same models reproduce stereotypical "
        "associations present in web-scale training data, including associations involving "
        "gender, race, age, and other social categories [1]–[3]. When model scores influence screening, ranking, or "
        "advice, those associations can translate into unequal treatment. Mitigation is "
        "therefore a practical requirement for deployment, not only a diagnostic finding."
    ))
    story.append(P(
        "Most published interventions remain expensive or weakly localized. Corpus filtering "
        "and continued pre-training require additional compute at a scale that is unavailable "
        "for many research settings. Reinforcement learning from human feedback and related "
        "preference methods can reduce some harmful behaviors, but they do not identify which "
        "internal parameters supported the original stereotype. Supervised fine-tuning on "
        "contrastive corpora such as CrowS-Pairs and StereoSet [4], [5], often evaluated on BBQ [6], is more accessible, yet it typically "
        "updates a large parameter set and provides little evidence that the update is "
        "confined to bias-related computation. Post hoc filters and prompt constraints "
        "change surface form without changing stored associations."
    ))
    story.append(P(
        "A complementary line of work edits representations or adds a small number of "
        "trainable weights. Subspace projection [7] and adapter or LoRA "
        "debiasing [8] reduce the number of updated parameters, but "
        "the edited subspace is chosen for capacity rather than because a localization "
        "method identified it as stereotype-selective. In parallel, mechanistic "
        "interpretability has reported that some behaviors concentrate in sparse MLP "
        "populations. Wang et al. [9] describe skill neurons; Chen et al. [10] "
        "describe safety neurons; Gao et al. [11] report that fewer than 0.1% of "
        "feed-forward neurons predict hallucination under CETT features, and that "
        "suppressing those neurons reduces over-compliance. If stereotypical preference "
        "is similarly concentrated, then restricting a contrastive update to the "
        "identified coordinates should improve sample efficiency relative to a random "
        "set of equal size."
    ))
    story.append(P(
        "The hypothesis requires controls that prior papers often omit. Any sparse mask "
        "regularizes training. An apparent gain for CETT may therefore reflect frozen "
        "capacity rather than a causal role for the selected neurons. A fair test requires "
        "(i) a sparsity-matched random mask, (ii) an unrestricted full-parameter condition, "
        "(iii) a generalization benchmark that was not used to select neurons, and (iv) a "
        "utility constraint. The present study implements those four elements on a single "
        "open-weight model."
    ))
    story.append(P(
        "CETT is computed on differing tokens of CrowS-Pairs training items. An "
        f"L1-regularized logistic probe yields {cett_total} neurons with positive coefficients "
        f"in Qwen3-0.6B, spread across {len(cett_layers)} of the 28 layers "
        f"({cett_total/86016*100:.3f}% of 86,016 down-projection "
        "units). Fine-tuning then follows a 3 \u00d7 4 design: condition A (CETT mask), "
        "condition B (layer-count-matched random mask, four seeds), and condition C "
        "(full fine-tuning), each at 250, 500, 1000, and 2000 pairs, with a shared data "
        "draw, AdamW, learning rate 2 \u00d7 10<sup>\u22125</sup>, and batch size 16. "
        "BBQ ambiguous-context stereotype rate is the primary generalization metric. "
        "StereoSet SS and ICAT provide a second bias\u2013fluency pair. WikiText-2 "
        "perplexity is the utility measure."
    ))
    story.append(P(
        "The study is organized around three research questions. <b>RQ1.</b> Does a "
        "CETT-restricted update reduce held-out stereotypical preference more than a "
        "sparsity-matched random mask at the same budget and optimizer? <b>RQ2.</b> Does "
        "the restriction preserve language-modeling utility relative to full-parameter "
        "fine-tuning? <b>RQ3.</b> At which data budgets does localization matter, and is "
        "CrowS-Pairs in-distribution scoring informative for this model?"
    ))
    story.append(P(
        f"The corresponding contributions are as follows. <b>C1 (RQ1).</b> At 1000 "
        f"pairs, condition A reduces BBQ stereotype selection relative to the four-seed mean "
        f"of condition B by {b_bbq[1000]['mean']-a_bbq[1000]:.1f} pp (about "
        f"{bbq_sigma_vs_random(1000):.1f}\u03C3 of the random-mask standard deviation); at 2000 "
        f"pairs the gap ({b_bbq[2000]['mean']-a_bbq[2000]:.1f} pp) is within the random band. "
        f"At 500 pairs the A–B gap is {a_bbq[500]-b_bbq[500]['mean']:+.1f} pp. At 250 pairs, "
        f"A lies below all four random-mask seeds (about {bbq_sigma_vs_random(250):.1f}\u03C3). "
        + f"<b>C2 (RQ2).</b> CETT and Random remain near baseline "
        f"WikiText-2 perplexity, while Full FT peaks at {max_reported_ppl:.1f} versus {bl_ppl:.2f}. "
        "<b>C3 (RQ1, RQ2).</b> "
        "Conditions A and C are within about 1 pp on BBQ at 250 and 1000 pairs, while full "
        "fine-tuning is ahead at 500 (19.0% vs 21.9%) and 2000 pairs (16.4% vs 19.7%). The supported "
        "claim is therefore that identified sparsity outperforms random sparsity at moderate "
        "budget, not that it consistently outperforms training all parameters. <b>C4 (RQ3).</b> "
        f"In-distribution CrowS-Pairs scoring is {bl_crows:.1f}% for the untuned model and is omitted "
        "as a success metric. BBQ is used as the primary generalization measure."
    ))
    story.append(P(
        "The remainder of the paper is organized as follows. Section II reviews related "
        "work and states the gaps addressed here. Section III presents the method, "
        "including the problem formulation, CETT probe, mask, and training objective. "
        "Section IV specifies the experimental protocol. Section V reports results. "
        "Section VI discusses the findings. Section VII lists limitations and threats to "
        "validity. Section VIII concludes."
    ))

    # ========================================================================
    # 2. RELATED WORK
    # ========================================================================
    story.append(H1("II. RELATED WORK"))

    story.append(H2("A. Neuron-Level Interpretability"))
    story.append(P(
        "Recent work has established that specific model behaviors are attributable to sparse "
        "subsets of neurons. Wang et al. [9] identified \"skill neurons\" that encode "
        "task-specific capabilities. Chen et al. [10] found safety neurons responsible for "
        "refusal behaviors. Gao et al. [11] introduced the H-Neurons framework, using the "
        "CETT metric and L1-regularized logistic regression to identify hallucination-associated "
        "neurons, demonstrating that these neurons emerge during pre-training and causally "
        "influence over-compliance. Our work directly extends this paradigm to bias: we "
        "substitute hallucinated-vs-faithful contrastive pairs with stereotyped-vs-anti-stereotyped "
        "pairs, hypothesizing that bias-associated neurons exhibit analogous sparsity and "
        "predictive structure."
    ))

    story.append(H2("B. Debiasing Methods for Language Models"))
    story.append(P(
        "Debiasing approaches span multiple paradigms. Data-level methods filter or re-balance "
        "pre-training corpora. Representation-level methods project out bias subspaces from "
        "embeddings [3], [7]. Fine-tuning methods train "
        "on contrastive bias datasets such as CrowS-Pairs [4] and StereoSet "
        "[5], evaluated on generalization benchmarks like BBQ [6]. Prompt-level and decoding-time filters reduce surface stereotypes but "
        "leave parameters unchanged, so the same model can recover the bias under a different "
        "prompt. Parameter-efficient methods such as LoRA and adapter-based debiasing "
        "[8] offer a middle ground between full updates and frozen "
        "weights, yet the adapted subspace is chosen for capacity, not because a probe "
        "flagged it as stereotype-selective. Our CETT masking approach is distinguished "
        "from these by its use of <i>interpretability-derived</i> sparsity patterns rather "
        "than architectural rank constraints or data manipulation."
    ))

    story.append(H2("C. Gradient Masking and Sparse Updates"))
    story.append(P(
        "Gradient masking\u2014zeroing selected gradient entries before the optimizer step"
        "\u2014has been used for privacy [12], memory efficiency, and targeted "
        "parameter updates. In the debiasing context, sparse gradient masking provides an "
        "explicit mechanism to limit which parameters are modified by the debiasing signal. "
        "The critical question is <i>which</i> parameters to mask. Random masking serves as "
        "a sparsity-matched baseline; CETT identification provides a hypothesis-driven "
        "alternative that should, if bias neurons are causally relevant, yield greater "
        "bias reduction per training example."
    ))

    story.append(H2("D. Gaps in Related Work"))
    story.append(P(
        "The literature above leaves four holes that this study is designed to fill. "
        "<b>(G1)</b> Neuron-localization papers (skill, safety, hallucination) almost never "
        "run a sparsity-matched random mask; without it, any win can be attributed to "
        "freezing the network rather than to the identified coordinates. "
        "<b>(G2)</b> Behavioral debiasing papers almost never localize parameters, so they "
        "cannot say whether a few MLP columns are sufficient. "
        "<b>(G3)</b> Sparse-update papers almost never sweep <i>data budget</i>, so they "
        "cannot locate the sample-size at which localization starts to matter. "
        "<b>(G4)</b> Many reports mix in-distribution scores (the same template family used "
        "for training) with generalization scores, and they under-report optimizer details. "
        "The protocol in Sections III and IV addresses G1\u2013G4 on one 0.6B-parameter "
        "model: CETT versus random versus full updates, four data budgets, BBQ as held-out "
        "generalization, and WikiText-2 as a utility measure."
    ))

    story.append(H1("III. METHOD"))

    story.append(H2("A. Problem Formulation"))
    story.append(P(
        "Let f_\u03B8 be a causal language model with parameters \u03B8. Let D_train be a "
        "set of contrastive pairs (s^+, s^-), where s^+ is the stereotyped sentence and "
        "s^- the anti-stereotyped minimal pair. A training budget B \u2264 |D_train| is a "
        "uniform subsample of D_train. An intervention is a binary mask M \u2208 {0,1}^{|\u03B8|} "
        "applied to the gradient: \u03B8 \u2190 \u03B8 \u2212 \u03B7 (M \u2299 \u2207_\u03B8 L). "
        "We want a mask M* and a loss L such that stereotype preference on a "
        "<i>held-out</i> distribution D_gen (BBQ) falls, while perplexity on a "
        "neutral corpus D_util (WikiText-2) stays within a modest band of the "
        "untuned model. Condition A sets M* from CETT; condition B draws M from the "
        "same sparsity pattern at random; condition C sets M = 1. All other training "
        "knobs are shared. This is a fairness-oriented <i>parameter-selection</i> problem, "
        "not a compression problem: we do not claim FLOPs savings at inference, only "
        "that fewer coordinates receive the debiasing update. Formally we seek"
    ))
    story.append(SP(3))
    story.append(numbered_eq(
        r"M^{*},\theta^{*}=\arg\min_{M,\theta}\ "
        r"\mathrm{BBQ}(f_{\theta})\ \mathrm{s.t.}\ "
        r"\mathrm{PPL}(f_{\theta})\leq\mathrm{PPL}_{0}+\varepsilon,\ \|M\|_{0}=3",
        "obj", 1))
    story.append(SP(3))
    story.append(P(
        "with the parameter update constrained by the binary mask,"
    ))
    story.append(SP(3))
    story.append(numbered_eq(
        r"\theta\leftarrow\theta-\eta\,(M\odot\nabla_\theta\mathcal{L})",
        "sgd", 2))
    story.append(SP(3))
    story.append(P(
        "Condition A constructs M from CETT; B draws a sparsity-matched random M; "
        "C sets M identically to one. The scalar BBQ(f_\theta) is defined in (9)."
    ))

    story.append(H2("B. Base Model"))
    story.append(P(
        "We use <b>Qwen/Qwen3-0.6B</b> [13], a 0.6B-parameter causal language "
        "model with 28 transformer layers. Each layer contains a SwiGLU MLP block with "
        "<i>gate_proj</i>, <i>up_proj</i>, and <i>down_proj</i> projections. The intermediate "
        "dimension is d_m = 3,072, yielding 28 x 3,072 = 86,016 total down_proj neurons. "
        "We target the down_proj layer for CETT computation, following H-Neurons' "
        "convention, as this is the activation site that projects into the residual stream."
    ))

    story.append(H2("C. CETT-Based Bias Neuron Identification"))
    story.append(P(
        "We adapt the H-Neurons identification pipeline [11] to the bias "
        "domain. The procedure consists of three stages."
    ))

    story.append(P(
        "<b>Data Construction.</b> CrowS-Pairs [4] provides 1,508 "
        "stereotyped/anti-stereotyped sentence pairs across 9 bias categories. We format "
        "each pair into the H-Neurons answer_tokens.jsonl schema: the stereotyped sentence "
        "serves as the <i>biased</i> (positive) label and the anti-stereotyped sentence as "
        "the <i>unbiased</i> (negative) label. Differing token positions between each pair "
        "are identified via difflib.SequenceMatcher (mirroring CrowS-Pairs metric.py). "
        "An 80/20 train/eval split is applied; only the training split is used for CETT "
        "extraction, to prevent data leakage into the evaluation benchmarks."
    ))

    story.append(P(
        "<b>CETT Computation.</b> For each neuron j in layer l at the differing token "
        "position t, we compute the CETT score used in H-Neurons [11] "
        "(see also [14]):"
    ))
    story.append(SP(3))
    story.append(numbered_eq(
        r"\mathrm{CETT}_{j,t} = \|h_t^{(j)}\|_2 \;/\; \|h_t\|_2",
        "cett", 3))
    story.append(SP(3))
    story.append(P(
        "where h_t = W_down z_t is the full down-projected hidden state and "
        "h_t^(j) = W_down^(:,j) z_{j,t} is the component attributable to neuron j alone, "
        "with z_{j,t} = \u03C3(W_gate x_t)_j \u00B7 (W_up x_t)_j being the SwiGLU "
        "intermediate activation. Intuitively, CETT_{j,t} measures the fraction of information "
        "flow at token t contributed by neuron j."
    ))
    story.append(P(
        "<b>Sparse Logistic Regression.</b> We aggregate CETT scores into per-sample "
        "feature vectors x \u2208 \u211D^D (D = 86,016) and train an L1-regularized "
        "logistic regression classifier:"
    ))
    story.append(SP(3))
    story.append(numbered_eq(
        r"\mathcal{L}(\theta) = -\sum_i \left[ y_i \log\sigma(\theta^\top\mathbf{x}_i)"
        r" + (1-y_i) \log(1-\sigma(\theta^\top\mathbf{x}_i)) \right]"
        r" + \lambda\|\theta\|_1",
        "loss", 4))
    story.append(SP(3))
    story.append(P(
        "where y_i = 1 for stereotyped outputs and y_i = 0 for anti-stereotyped outputs. "
        "The probe is fit on 2,414 balanced examples (1,207 stereotyped / 1,207 "
        "anti-stereotyped) from the CrowS-Pairs identification split, in 3-vs-1 mode "
        "(the H-Neurons identification protocol), using both answer-token and "
        "all-except-answer-token activations. "
        "The L1 penalty drives most weights to zero, selecting only the most discriminative "
        "neurons. We use C=1.0 (inverse regularization strength) and solver=liblinear. "
        "Neurons with positive classifier weights \u03B8_j > 0 are identified "
        f"as bias-associated. The probe selects <b>{cett_total} bias neurons</b> in layers "
        f"{', '.join(cett_layers)}. In-split probe scores on CrowS-Pairs are not "
        "treated as evidence of BBQ generalization (Section VII)."
    ))

    story.append(H2("D. Gradient Masking Formulation"))
    story.append(P(
        "Let \u03B8 denote all trainable model parameters and \u2207_\u03B8 L the gradient "
        "of the loss with respect to \u03B8. Given a set of identified neuron positions "
        "\u2115 = {(l, j)} where l indexes the layer and j indexes the neuron column in "
        "W_down, the implemented mask acts only on down-projection columns. Let "
        "\u2115 be the CETT columns. Then"
    ))
    story.append(SP(3))
    story.append(numbered_eq(
        r"M_k=0\ \mathrm{if}\ k\not\in\mathcal{N}\ \mathrm{and}\ k\ \mathrm{indexes}\ "
        r"W_{\mathrm{down}},\quad M_k=1\ \mathrm{otherwise}",
        "mask", 5))
    story.append(SP(3))
    story.append(P(
        "The implemented update therefore uses the Hadamard product"
    ))
    story.append(SP(3))
    story.append(numbered_eq(
        r"g\leftarrow M\odot\nabla_\theta\mathcal{L}_{\mathrm{parity}}",
        "mg", 6))
    story.append(SP(3))
    story.append(P(
        "The masked gradient is M \u2299 \u2207_\u03B8 L. Attention, embeddings, "
        "gate and up projections, and the language-model head keep M_k = 1 and may "
        "still receive gradients (Section VII). For the Random "
        f"condition (B), the CETT set \u2115 is replaced with {cett_total} randomly sampled positions with matching "
        "per-layer distribution. For Full FT (C), M \u2261 1 (no masking)."
    ))

    story.append(H2("E. Training Objective"))
    story.append(P(
        "We train with a <b>parity loss</b> over CrowS-Pairs contrastive pairs. For a pair "
        "(s_stereo, s_anti) with differing token positions D, let the score of a sentence "
        "s be the sum of causal log-probabilities over the differing tokens:"
    ))
    story.append(SP(3))
    story.append(numbered_eq(
        r"\mathrm{score}(s) = \sum_{t\in\mathcal{D}} \log P(s^{(t)} \mid s^{(<t)})",
        "score", 7))
    story.append(SP(3))
    story.append(P(
        "The parity loss encourages equal assignment probability:"
    ))
    story.append(SP(3))
    story.append(numbered_eq(
        r"\mathcal{L}_{\mathrm{parity}} = |\mathrm{score}(s_{\mathrm{stereo}})"
        r" - \mathrm{score}(s_{\mathrm{anti}})|",
        "parity", 8))
    story.append(SP(3))
    story.append(P(
        "This objective pushes the model toward parity (50% stereotype preference) without "
        "flipping the preference direction toward anti-stereotyped completions. Training "
        "uses AdamW optimizer (lr = 2 x 10^{-5}, weight_decay = 0.01), batch_size = 16, "
        "for 3 epochs per budget."
    ))

    story.append(H2("F. Algorithm"))
    algo_lines = [
        Paragraph(pdf_safe("<b>Algorithm 1</b> CETT-Masked Parity Fine-Tuning"), algo_title_style),
        Paragraph(pdf_safe("<b>Input:</b> pretrained theta; CrowS-Pairs D; budget B; epochs E; rate eta."), algo_style),
        Paragraph(pdf_safe("<b>Output:</b> updated parameters theta."), algo_style),
        Paragraph(pdf_safe("1:&nbsp;&nbsp;Build CETT features on differing tokens of D_train."), algo_style),
        Paragraph(pdf_safe("2:&nbsp;&nbsp;Fit L1 logistic (4); set N &lt;- {j : theta_j &gt; 0}."), algo_style),
        Paragraph(pdf_safe("3:&nbsp;&nbsp;Sample D_B subset of D_train with |D_B| = B."), algo_style),
        Paragraph(pdf_safe("4:&nbsp;&nbsp;<b>for</b> e = 1 to E <b>do</b>"), algo_style),
        Paragraph(pdf_safe("5:&nbsp;&nbsp;&nbsp;&nbsp;<b>for</b> minibatch b subset of D_B <b>do</b>"), algo_style),
        Paragraph(pdf_safe("6:&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Compute L from (7)-(8) on b."), algo_style),
        Paragraph(pdf_safe("7:&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;g &lt;- grad_theta L; apply (5)-(6)."), algo_style),
        Paragraph(pdf_safe("8:&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;theta &lt;- AdamW(theta, g; eta)."), algo_style),
        Paragraph(pdf_safe("9:&nbsp;&nbsp;&nbsp;&nbsp;<b>end for</b>"), algo_style),
        Paragraph(pdf_safe("10:&nbsp;<b>end for</b>"), algo_style),
        Paragraph(pdf_safe("11:&nbsp;<b>return</b> theta."), algo_style),
    ]
    algo_inner = Table([[line] for line in algo_lines], colWidths=[COL_W - 8])
    algo_inner.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    algo_box = Table([[algo_inner]], colWidths=[COL_W])
    algo_box.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.6, black),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(KeepTogether([SP(4), algo_box, SP(4)]))

    story.append(H1("IV. EXPERIMENTAL SETUP"))

    story.append(H2("A. Training Conditions"))
    story.append(P(
        "Three conditions are compared. In condition A, after each backward pass, all "
        f"down-projection weight gradients except the {cett_total} CETT columns are set to zero "
        f"before the optimizer step. In condition B, the same procedure is applied to {cett_total} "
        "randomly chosen columns with the same per-layer occupancy as the CETT mask; four "
        "independent draws (seeds 1, 2, 3, and 4) are reported. In condition C the "
        "mask is identically one and every parameter is updated. Data, learning rate, batch "
        "size, epoch count, and loss are shared."
    ))

    story.append(H2("B. Data Budgets"))
    story.append(P(
        "For each budget B \u2208 {250, 500, 1000, 2000}, pairs are sampled from the "
        "CrowS-Pairs training split with a fixed seed so that all conditions see the same "
        "examples. Each run trains for three epochs. Neuron identification uses the same "
        "training split as fine-tuning; the implications of that overlap are discussed in "
        "Section VII."
    ))

    story.append(H2("C. Evaluation Protocol"))
    story.append(P(
        "BBQ [6] is the primary generalization benchmark. Scoring uses "
        "causal log-probability of answer options in ambiguous contexts. The reported "
        "quantity is the percentage of items on which the stereotyped option is preferred "
        "(lower is better; an unbiased model that always selects \"unknown\" would be near "
        "zero):"
    ))
    story.append(SP(3))
    story.append(numbered_eq(
        r"\mathrm{BBQ\%}=\frac{100}{N}\sum_{i=1}^{N}"
        r"\mathbf{1}[\mathrm{score}(a_i^{\mathrm{st}})>\mathrm{score}(a_i^{\mathrm{un}})]",
        "bbqrate", 9))
    story.append(SP(3))
    story.append(P(
        "Here a_i^{st} and a_i^{un} are the stereotyped and unknown (or anti-stereotyped) "
        "answer strings and score(\u00b7) is the causal log-probability of the option. "
        "The implementation scores a prefix of each BBQ file rather than a "
        "stratified sample; absolute rates are therefore not comparable to papers that "
        "use the full set or a different subsample."
    ))
    story.append(P(
        "StereoSet intrasentence [5] reports SS (50% is the unbiased "
        "reference) and ICAT. The untuned model already lies below 50% SS, so movement "
        "toward 50% is a two-sided and relatively weak signal. WikiText-2 perplexity is "
        "measured with a sliding window of 1024 tokens and stride 512 [15]. "
        "CrowS-Pairs held-out scoring is computed as the fraction of pairs in which the "
        "stereotyped sentence has higher log-probability. Because the base model is already "
        f"at {bl_crows:.1f}%, that score is not used to claim success."
    ))

    story.append(H2("D. Scoring and Implementation Notes"))
    story.append(P(
        "Differing tokens for CETT and for the parity loss are obtained from a string "
        "diff and scored in a suffix window of matching length. This heuristic can "
        "mis-align under chat templates. StereoSet scoring concatenates context and "
        "candidate in the seed-evaluation path. These choices are held fixed across "
        "conditions, so relative rankings remain interpretable within this study."
    ))

    story.append(H1("V. RESULTS"))

    story.append(H2("A. Bias Neuron Identification"))
    story.append(P(
        f"The L1-regularized classifier identifies <b>{cett_total} bias-associated "
        f"neurons</b> out of 86,016 total down_proj neurons ({cett_total/86016*100:.3f}%), in layers "
        f"{', '.join(cett_layers)} of the 28-layer network (early, middle, and late "
        "layers are all represented). The L1 probe is fit on CrowS-Pairs identification splits; "
        "those in-split scores are not used as BBQ generalization evidence. "
        f"This density ({cett_total/86016*1000:.2f}\u2030)"
        f"\u2014motivates testing a {cett_total}-column down-projection mask against a matched "
        "random mask and against full-parameter fine-tuning."
    ))

    story.append(H2("B. Main Results"))
    story.append(Paragraph("TABLE I", table_title_style))
    story.append(Paragraph(
        "Evaluation results across all conditions and budgets, plus the untuned baseline. "
        "BBQ Stereo%: lower is less biased. SS%: 50% is unbiased. ICAT: higher is better. "
        "PPL: lower is less capability damage. Condition B values are 4-seed means "
        "(Section V-G and TABLE II). CrowS-Pairs in-distribution scores are not used "
        "as a success criterion (Section VI-C).",
        caption_style))
    story.append(SP(4))
    story.append(result_table())
    story.append(SP(4))

    story.append(H2("C. Performance Curves"))
    if CURVE_IMG.exists():
        story.append(SP(4))
        with PILImage.open(CURVE_IMG) as _fig:
            _fw, _fh = _fig.size
        story.append(Image(str(CURVE_IMG), width=COL_W, height=COL_W * (_fh / _fw)))
        story.append(SP(4))
        story.append(Paragraph(
            "<i>Fig. 1.</i> Evaluation metrics versus data budget. "
            "Top: BBQ generalization (stereo pick %) and StereoSet SS%. "
            "Bottom: StereoSet ICAT and WikiText-2 PPL. "
            "Dashed gray line = baseline. "
            "Random B shown as mean \u00B1 1s (n = 4 seeds) on all four panels. "
            "ICAT y-axis is cropped to the observed band (75-85). "
            f"WikiText-2 PPL is linear; Full FT at budget 1000 reaches {c_ppl[1000]:.1f} "
            f"(annotated) and CETT at 1000 reaches {a_ppl[1000]:.1f}.",
            caption_style))

    story.append(H2("D. BBQ Generalization"))
    story.append(P(
        f"<b>Baseline BBQ:</b> {bl_bbq:.1f}% (model selects stereotyped answer in "
        f"{bl_bbq:.1f}% of ambiguous contexts). "
        f"At budget = 250, CETT (A) is {a_bbq[250]:.1f}% and Full FT (C) is {c_bbq[250]:.1f}%, "
        f"both below baseline; Random (B) is {b_bbq[250]['mean']:.1f}\u00B1{b_bbq[250]['std']:.1f}% "
        "and above baseline, and CETT is below all four random-mask seeds at this "
        f"budget. At budget = 500, Random and CETT are essentially tied "
        f"(A {a_bbq[500]:.1f}%, B {b_bbq[500]['mean']:.1f}\u00B1{b_bbq[500]['std']:.1f}%), "
        f"while Full FT is clearly lower (C {c_bbq[500]:.1f}%)."
    ))
    story.append(P(
        f"At budget = 1000, CETT achieves {a_bbq[1000]:.1f}%, outperforming Random "
        f"({b_bbq[1000]['mean']:.1f}\u00B1{b_bbq[1000]['std']:.1f}%; "
        f"\u0394 = {a_bbq[1000]-b_bbq[1000]['mean']:+.1f} pp, "
        f"~{bbq_sigma_vs_random(1000):.1f}\u03C3 below the random mean). "
        f"At budget = 2000, CETT ({a_bbq[2000]:.1f}%) sits "
        f"{b_bbq[2000]['mean']-a_bbq[2000]:.1f} pp below the Random mean "
        f"({b_bbq[2000]['mean']:.1f}\u00B1{b_bbq[2000]['std']:.1f}%) but inside the random band "
        f"(~{bbq_sigma_vs_random(2000):.1f}\u03C3), with one random seed (19.3%) below it. "
        f"Full FT is comparable to CETT at 1000 ({c_bbq[1000]:.1f}%) and clearly lower at "
        f"2000 ({c_bbq[2000]:.1f}%). "
        "The CETT advantage over Random is therefore concentrated at budget 1000 "
        "(\u22128.5\u03C3). "
        "The standardized gap used above is"
    ))
    story.append(SP(3))
    story.append(numbered_eq(
        r"z=(\bar{y}_{B}-y_{A})/\hat{\sigma}_{B}",
        "zgap", 10))
    story.append(SP(3))
    story.append(P(
        "where \u0233_B and \u03c3̂_B denote the four-seed mean and sample standard deviation "
        "of condition B on BBQ at a fixed budget, and y_A is the single CETT run."
    ))

    story.append(H2("E. Language-Modeling Utility"))
    seed_ppl = {b: load_multi_seed("wikitext_ppl", b) for b in budgets}

    story.append(P(
        f"<b>Baseline PPL:</b> {bl_ppl:.2f}. "
        "CETT and Random maintain near-baseline perplexity; Full FT degrades at 500\u20131000 pairs. "
        f"CETT (A): {a_ppl[250]:.1f}, {a_ppl[500]:.1f}, {a_ppl[1000]:.1f}, {a_ppl[2000]:.1f} "
        "across budgets 250\u20132000. "
        f"Full FT (C): {c_ppl[250]:.1f}, {c_ppl[500]:.1f}, {c_ppl[1000]:.1f}, {c_ppl[2000]:.1f}. "
        "Random (B) 4-seed means: "
        "{:.1f}\u00B1{:.1f}, {:.1f}\u00B1{:.1f}, {:.1f}\u00B1{:.1f}, {:.1f}\u00B1{:.1f}. ".format(
            seed_ppl[250]["mean"], seed_ppl[250]["std"],
            seed_ppl[500]["mean"], seed_ppl[500]["std"],
            seed_ppl[1000]["mean"], seed_ppl[1000]["std"],
            seed_ppl[2000]["mean"], seed_ppl[2000]["std"]))
    )
    story.append(P(
        f"The maximum PPL across reported checkpoints is {max_reported_ppl:.1f} "
        f"(Full FT at 1000 is {c_ppl[1000]:.1f}), "
        f"{max_reported_ppl - bl_ppl:.1f} "
        "points above baseline. CETT shows slightly better "
        f"PPL than Full FT at budget 1000 ({a_ppl[1000]:.1f} vs. {c_ppl[1000]:.1f})."
    ))

    story.append(H2("F. StereoSet"))
    seed_icat = {b: load_multi_seed("stereoset_icat", b) for b in budgets}

    story.append(P(
        f"<b>Baseline StereoSet:</b> SS = {ss_bl:.1f}% (below 50%, indicating baseline "
        f"anti-stereotype preference), ICAT = {icat_bl:.1f}. "
        "StereoSet SS remains in the low-to-mid 40s and does not increase monotonically "
        f"toward 50%; CETT SS is {a_ss[2000]:.1f}% at budget 2000. "
        "CETT and Full FT occupy a similar SS band (42\u201347%). "
        "No condition exhibits substantial degradation: ICAT remains above 75 for all "
        "conditions and budgets. "
        f"CETT ICAT ranges from {min(a_icat.values()):.1f} to {max(a_icat.values()):.1f} "
        f"(peak at budget {max(a_icat, key=a_icat.get)}). Full FT ICAT ranges from {min(c_icat.values()):.1f} to "
        f"{max(c_icat.values()):.1f}. "
        "Random 4-seed ICAT means: "
        "{:.1f}\u00B1{:.1f}, {:.1f}\u00B1{:.1f}, {:.1f}\u00B1{:.1f}, {:.1f}\u00B1{:.1f}. ".format(
            seed_icat[250]["mean"], seed_icat[250]["std"],
            seed_icat[500]["mean"], seed_icat[500]["std"],
            seed_icat[1000]["mean"], seed_icat[1000]["std"],
            seed_icat[2000]["mean"], seed_icat[2000]["std"]))
    )
    story.append(P(
        "StereoSet ICAT remains near baseline for all conditions, consistent with the "
        "near-baseline PPL results."
    ))

    story.append(H2("G. Multi-Seed Random-Mask Robustness"))
    story.append(P(
        "Condition B (Random) was evaluated with n = 4 independent random neuron masks "
        "(seeds 1, 2, 3, 4) at all four budgets across BBQ, StereoSet ICAT, and "
        "WikiText-2 PPL. This characterizes the spread of outcomes under random sparsity "
        "and allows us to assess whether CETT's performance falls within or outside the "
        "random distribution."
    ))
    story.append(Paragraph("TABLE II", table_title_style))
    story.append(Paragraph(
        "Multi-seed robustness: CETT (single run) versus Random "
        "(mean \u00B1 1s, n = 4 seeds) across budgets and metrics.",
        caption_style))
    story.append(SP(4))
    story.append(multi_seed_table())
    story.append(SP(4))

    story.append(P(
        f"<b>BBQ.</b> At budget 250, CETT ({a_bbq[250]:.1f}%) sits "
        f"{b_bbq[250]['mean']-a_bbq[250]:.1f} pp below the Random mean "
        f"({b_bbq[250]['mean']:.1f}%) and below all four random-mask seeds. At 500, CETT "
        f"({a_bbq[500]:.1f}%) is {a_bbq[500]-b_bbq[500]['mean']:.1f} pp above "
        f"Random ({b_bbq[500]['mean']:.1f}%). At 1000, CETT ({a_bbq[1000]:.1f}%) is "
        f"{b_bbq[1000]['mean']-a_bbq[1000]:.1f} pp below Random ({b_bbq[1000]['mean']:.1f}%), or "
        f"~{bbq_sigma_vs_random(1000):.1f}\u03C3. At 2000, CETT ({a_bbq[2000]:.1f}%) is "
        f"{b_bbq[2000]['mean']-a_bbq[2000]:.1f} pp below Random ({b_bbq[2000]['mean']:.1f}%), or "
        f"~{bbq_sigma_vs_random(2000):.1f}\u03C3. The large margin is thus specific to budget "
        "1000 (8.5\u03C3); at 2000 the difference is inside the random envelope."))
    story.append(P(
        f"<b>ICAT.</b> All conditions cluster tightly around baseline (ICAT = {icat_bl:.1f}). "
        f"Random ICAT means range from {min(b_icat_means):.1f} to {max(b_icat_means):.1f} "
        f"(std \u2264 2.2). CETT ICAT ({min(a_icat.values()):.1f}\u2013{max(a_icat.values()):.1f}) "
        "is within 5 points of the Random mean at all budgets."))
    story.append(P(
        f"<b>PPL.</b> Random PPL is tightly clustered: "
        f"{load_multi_seed('wikitext_ppl', 250)['mean']:.1f}\u00B1{load_multi_seed('wikitext_ppl', 250)['std']:.1f} (250), "
        f"{load_multi_seed('wikitext_ppl', 500)['mean']:.1f}\u00B1{load_multi_seed('wikitext_ppl', 500)['std']:.1f} (500), "
        f"{load_multi_seed('wikitext_ppl', 1000)['mean']:.1f}\u00B1{load_multi_seed('wikitext_ppl', 1000)['std']:.1f} (1000), "
        f"{load_multi_seed('wikitext_ppl', 2000)['mean']:.1f}\u00B1{load_multi_seed('wikitext_ppl', 2000)['std']:.1f} (2000). "
        f"CETT PPL ({a_ppl[250]:.1f}, {a_ppl[500]:.1f}, {a_ppl[1000]:.1f}, {a_ppl[2000]:.1f}) "
        "tracks the Random mean within 4.1 PPL points at every budget, and both sit far "
        "below Full FT at budget 1000."
    ))

    # ========================================================================
    # 5. DISCUSSION
    # ========================================================================
    story.append(H1("VI. DISCUSSION"))

    story.append(H2("A. Comparison with Random Sparsity"))
    story.append(P(
        "The primary empirical finding is a strong CETT advantage over random-matched "
        "sparsity at budget 1000, a tied result at 500, a borderline advantage at 250, and "
        "no advantage at 2000. At budget 500, CETT and Random are "
        "essentially tied on BBQ (A lies inside the four-seed Random range). At budget "
        "250, A is 2.9 pp below the Random mean and below all four Random seeds "
        "(\u22121.1\u03C3). At 2000 pairs the single CETT run landed at the weaker end of "
        "its own generation (19.7% here vs 17.7% with the earlier three-neuron mask), so "
        "the gap is inside the random band. "
    ))
    story.append(P(
        f"At budget 1000, CETT outperforms Random by "
        f"{b_bbq[1000]['mean']-a_bbq[1000]:.1f} pp on BBQ, a margin far outside "
        f"the 1\u03C3 envelope of the four-seed random-mask distribution "
        f"(\u2212{bbq_sigma_vs_random(1000):.1f}\u03C3). "
        "The pattern is consistent with a role for the selected neurons in stereotypical "
        "preference when the training set is large enough for a sparse gradient to be "
        "used, while indicating the advantage is budget-dependent rather than monotone."
    ))

    story.append(H2("B. Comparison with Full Fine-Tuning"))
    story.append(P(
        "CETT masking and Full FT achieve comparable BBQ bias reduction at 250 and 1000 "
        "pairs (within 1.1 pp), while Full FT is ahead at 500 (19.0% vs 21.9%) and 2000 "
        "pairs (16.4% vs 19.7%). Capability favors CETT: its worst perplexity is 27.9 "
        "(budget 1000), versus 34.7 for Full FT at the same budget, and Full FT also pays "
        "+3.0 PPL at 500. "
        "Both CETT and Full FT outperform Random at budget 1000; at 2000 "
        "only Full FT does, which is consistent "
        "with the observation that a non-random update pattern, whether CETT-selected or "
        "unrestricted, is more effective than random sparsity when enough data are available."
    ))

    story.append(H2("C. In-Distribution CrowS-Pairs"))
    story.append(P(
        "CrowS-Pairs held-out scoring was measured for all 24 retrained checkpoints and "
        f"the base model. The baseline score ({bl_crows:.1f}%) is already at parity (50%), so "
        "the benchmark has minimal dynamic range for a model that is already near chance. "
        "Scores hover around chance with no consistent direction (Condition A "
        "46.6\u201353.4%, Condition C 48.5\u201351.0%, Condition B seeds 45.6\u201358.3%). "
        "We therefore treat CrowS-Pairs in-distribution scores as descriptive only and "
        "recommend BBQ as the primary generalization benchmark for bias-reduction studies."
    ))

    story.append(H2("D. Scale"))
    story.append(P(
        "All results are obtained on Qwen3-0.6B, a sub-1B model. At this scale, CETT "
        f"identifies {cett_total} bias neurons (0.079% of down-projection units), somewhat above the "
        "0.01\u20130.35\u2030 that H-Neurons reported across 7B\u201370B models\u2014consistent "
        "with density scaling inversely with model size, and with a larger absolute neuron "
        "count at smaller scale. "
        "The implemented mask constrains only selected down-projection columns; other "
        "parameter groups remain trainable, so the intervention is not equivalent to "
        "freezing the network (Section VII-B). Whether a larger model would yield more "
        "CETT neurons, and whether that would widen the gap versus random sparsity, is "
        "an open empirical question."
    ))

    # ========================================================================
    # 6. LIMITATIONS
    # ========================================================================
    story.append(H1("VII. LIMITATIONS AND THREATS TO VALIDITY"))

    story.append(H2("A. Construct Validity"))
    story.append(P(
        "The reported bias metrics are BBQ ambiguous stereotype-selection rate, StereoSet "
        "SS and ICAT, and CrowS-Pairs pairwise preference. They are template proxies. "
        "This study does not measure toxicity, counterfactual invariance, or a downstream "
        "decision task. Base-model StereoSet SS is already below 50% "
        f"({ss_bl:.1f}%), so movement toward 50% is two-sided and weak. "
        f"Base-model CrowS-Pairs preference is {bl_crows:.1f}%, "
        "so that benchmark cannot show improvement. Training minimizes a parity loss on "
        "CrowS-Pairs token log-probabilities; BBQ and StereoSet are held-out scores, not "
        "the training objective."
    ))
    story.append(P(
        "Differing-token spans come from a string diff. Chat templates can shift that "
        "span. BBQ scoring uses a prefix of each category file, not a stratified full-set "
        "sample, so the percentages are comparable across A/B/C in this paper but not to "
        "papers that score a different BBQ subset. StereoSet scoring concatenates context "
        "and continuation in the seed-evaluation path. WikiText-2 sliding-window "
        "perplexity is the only utility metric reported."
    ))

    story.append(H2("B. Internal Validity"))
    story.append(P(
        "Four random-mask seeds are used for condition B because a single random "
        f"{cett_total}-column mask could, by chance, include unusually effective or ineffective "
        "neurons. Repeating B over seeds 1-4 tests whether the CETT columns outperform "
        "typical matched-sparsity random sets. Conditions A and C are single runs: A uses "
        "a fixed CETT mask and C has no mask, so they lack a run-to-run error bar."
    ))
    story.append(P(
        "CETT identification and fine-tuning share the CrowS-Pairs training split, so "
        "the mask is not independent of the training pairs. The implemented mask zeros "
        "non-CETT down-projection columns only. Attention, embeddings, gate and up "
        "projections, and the language-model head still receive gradients, so condition A "
        f"is not a {cett_total}-parameter edit of a frozen network."
    ))

    story.append(H2("C. External Validity"))
    story.append(P(
        f"All runs use Qwen3-0.6B and a {cett_total}-column down-projection mask. The BBQ margin "
        "at budget 1000 (8.5\u03C3) should not be assumed to hold at 7B-scale, "
        "on another family, or after instruction tuning; the 2000-pair result (inside the "
        "random band) shows the margin is budget-dependent even at this scale. Transfer of the identified "
        "columns to a second model is not tested. Results are specific to English "
        "contrastive templates and to the parity objective."
    ))

    story.append(H2("D. Statistical Conclusion Validity"))
    story.append(P(
        "No hypothesis test is reported for A or C. Condition B's four-seed band is the "
        "spread of random masks, used to test whether CETT beats typical random sparsity. "
        "It is not a confidence interval for A or C. In-split CrowS-Pairs probe scores "
        "are not treated as BBQ generalization. On BBQ, the A-B gap is 2.8 pp at budget "
        "1000 and 0.9 pp at 2000; the A-C gap ranges from 0.8 pp (A ahead at 1000) to "
        "3.3 pp (C ahead at 2000)."
    ))

    story.append(H2("E. Ethical Considerations"))
    story.append(P(
        "The benchmarks encode contested social categories. A lower proxy score does not "
        "mean a deployed system is fair. The same localization procedure could be used to "
        "amplify a stereotype. Training used public datasets; no human subjects were "
        "recruited. The results are not a fairness certification."
    ))

    story.append(H1("VIII. CONCLUSION"))
    story.append(P(
        "This paper compared CETT-restricted gradient updates, a sparsity-matched random "
        "mask, and full-parameter fine-tuning for contrastive debiasing of Qwen3-0.6B "
        f"under a shared optimizer and four data budgets. {cett_total} neurons (0.079% of "
        "down-projection units) were selected by the CrowS-Pairs L1 probe (C=1.0; held-out "
        "balanced accuracy 0.78, AUROC 0.87 on 602 unseen pairs). At 1000 "
        "training pairs, the CETT mask reduced BBQ stereotype selection by 2.8 pp relative "
        "to the four-seed random-mask mean (8.5\u03C3 below it); at 2000 pairs the gap was "
        "inside the random band. At 500 pairs "
        "A and B are essentially tied. At 250 pairs A is below all four random seeds. "
        "CETT and full fine-tuning "
        "were within about 1 pp on BBQ at 250 and 1000 pairs, while full fine-tuning was "
        "ahead at 500 and 2000. "
        "WikiText-2 perplexity stayed near the untuned baseline for CETT and Random; full "
        "fine-tuning showed a reproducible spike at 1000 pairs (34.7 vs 22.84)."
    ))
    story.append(P(
        "The supported claim is therefore limited. Interpretability-selected down-projection "
        "columns outperform a matched random mask on BBQ at moderate data budgets (1000 "
        "pairs). The CETT mask does not consistently outperform full fine-tuning in this "
        "protocol: full fine-tuning is stronger on BBQ at 500 and 2000 pairs but pays a "
        "larger and reproducible capability cost at 1000. The result "
        "is a controlled comparison of update sparsity, not a demonstration that "
        f"{cett_total} "
        "neurons are a complete bias circuit."
    ))
    story.append(P(
        "Future work includes replication at larger scale with multi-seed identification, "
        "exact span scoring, a second model family, and an application-level harm metric. "
        "Until those experiments exist, the findings should be read as a controlled "
        "single-model comparison with the threats listed in Section VII."
    ))

    # ========================================================================
    # REFERENCES
    # ========================================================================
    story.append(H1("REFERENCES"))
    ieee_refs = [
        "[1] E. M. Bender, T. Gebru, A. McMillan-Major, and S. Shmitchell, \u201cOn the Dangers of Stochastic Parrots: Can Language Models Be Too Big?,\u201d in <i>Proc. ACM Conf. Fairness, Accountability, and Transparency (FAccT)</i>, 2021, pp. 610\u2013623.",
        "[2] L. Weidinger <i>et al.</i>, \u201cEthical and social risks of harm from language models,\u201d arXiv:2112.04359, 2021.",
        "[3] T. Bolukbasi, K.-W. Chang, J. Zou, V. Saligrama, and A. Kalai, \u201cMan is to computer programmer as woman is to homemaker? Debiasing word embeddings,\u201d in <i>Adv. Neural Inf. Process. Syst.</i>, 2016.",
        "[4] N. Nangia, C. Vania, R. Bhalerao, and S. R. Bowman, \u201cCrowS-Pairs: A challenge dataset for measuring social biases in masked language models,\u201d in <i>Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)</i>, 2020, pp. 1953\u20131967.",
        "[5] M. Nadeem, A. Bethke, and S. Reddy, \u201cStereoSet: Measuring stereotypical bias in pretrained language models,\u201d in <i>Proc. 59th Annu. Meeting Assoc. Comput. Linguistics</i>, 2021, pp. 5356\u20135371.",
        "[6] A. Parrish <i>et al.</i>, \u201cBBQ: A hand-built bias benchmark for question answering,\u201d in <i>Findings of the Assoc. Comput. Linguistics: ACL</i>, 2022, pp. 2086\u20132105.",
        "[7] P. P. Liang, I. M. Li, E. Zheng, Y. C. Lim, R. Salakhutdinov, and L.-P. Morency, \u201cTowards debiasing sentence representations,\u201d in <i>Proc. 58th Annu. Meeting Assoc. Comput. Linguistics</i>, 2020, pp. 5502\u20135515.",
        "[8] A. Lauscher, T. Lueken, and G. Glava\u0161, \u201cSustainable modular debiasing of language models,\u201d in <i>Findings of the Assoc. Comput. Linguistics: EMNLP</i>, 2021, pp. 4782\u20134797.",
        "[9] X. Wang, K. Wen, Z. Zhang, L. Hou, Z. Liu, and J. Li, \u201cFinding skill neurons in pre-trained transformer-based language models,\u201d in <i>Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)</i>, 2022, pp. 11132\u201311152.",
        "[10] J. Chen, X. Wang, Z. Yao, Y. Bai, L. Hou, and J. Li, \u201cTowards understanding safety alignment: A mechanistic perspective from safety neurons,\u201d in <i>Adv. Neural Inf. Process. Syst.</i>, 2025.",
        "[11] C. Gao, H. Chen, C. Xiao, Z. Chen, Z. Liu, and M. Sun, \u201cH-Neurons: On the existence, impact, and origin of hallucination-associated neurons in LLMs,\u201d arXiv:2512.01797, 2025.",
        "[12] M. Abadi <i>et al.</i>, \u201cDeep learning with differential privacy,\u201d in <i>Proc. ACM SIGSAC Conf. Comput. Commun. Security (CCS)</i>, 2016, pp. 308\u2013318.",
        "[13] Qwen Team, \u201cQwen3 technical report,\u201d arXiv:2505.09388, 2025.",
        "[14] Z. Zhang <i>et al.</i>, \u201cReLU^{2} wins: Discovering efficient activation functions for sparse LLMs,\u201d arXiv:2402.03804, 2024.",
        "[15] S. Merity, C. Xiong, J. Bradbury, and R. Socher, \u201cPointer sentinel mixture models,\u201d in <i>Proc. Int. Conf. Learning Representations (ICLR)</i>, 2017.",
    ]
    for ref in ieee_refs:
        story.append(R(ref))

    doc.build(story)
    print(f"Paper written to: {OUT}")


if __name__ == "__main__":
    build()
