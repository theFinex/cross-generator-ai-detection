"""
Render paper_crossgen.md to a clean PDF (DejaVuSerif Unicode fonts, styled tables,
clickable [N] citations, embedded figures). Run: python generate_pdf_crossgen.py
"""
import re, pathlib
import matplotlib as _mpl
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table,
                                TableStyle, HRFlowable)
from reportlab.platypus.flowables import AnchorFlowable
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily

PAPER = pathlib.Path(__file__).resolve().parent
FIGDIR = PAPER / "figures"
MD = PAPER / "paper_crossgen.md"
OUT = PAPER / "DCD_crossgen_paper.pdf"

FD = pathlib.Path(_mpl.__file__).parent / "mpl-data" / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DJ", str(FD/"DejaVuSerif.ttf")))
pdfmetrics.registerFont(TTFont("DJ-B", str(FD/"DejaVuSerif-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DJ-I", str(FD/"DejaVuSerif-Italic.ttf")))
pdfmetrics.registerFont(TTFont("DJ-BI", str(FD/"DejaVuSerif-BoldItalic.ttf")))
registerFontFamily("DJ", normal="DJ", bold="DJ-B", italic="DJ-I", boldItalic="DJ-BI")

HEAD = HexColor("#1A237E"); RULE = HexColor("#9E9E9E"); THBG = HexColor("#E8EAF6"); ALT = HexColor("#F5F5F5")
base = getSampleStyleSheet()["Normal"]
def S(**k): return ParagraphStyle("s"+str(len(k))+str(k.get('fontSize')), parent=base, **k)
sTitle = S(fontName="DJ-B", fontSize=15, leading=19, alignment=TA_CENTER, textColor=HEAD, spaceAfter=5)
sAuth  = S(fontName="DJ", fontSize=9, leading=12, alignment=TA_CENTER, spaceAfter=8)
sH     = S(fontName="DJ-B", fontSize=11.5, leading=15, textColor=HEAD, spaceBefore=12, spaceAfter=4)
sBody  = S(fontName="DJ", fontSize=9.3, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=5)
sAbs   = S(fontName="DJ", fontSize=9, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=6,
           leftIndent=18, rightIndent=18, backColor=HexColor("#F8F8FF"), borderPad=7)
sCap   = S(fontName="DJ-I", fontSize=8.3, leading=11, spaceBefore=2, spaceAfter=9)
sRef   = S(fontName="DJ", fontSize=8.3, leading=11.5, leftIndent=13, firstLineIndent=-13, spaceAfter=2.5)
sTH    = S(fontName="DJ-B", fontSize=7.8, leading=9.5, alignment=TA_CENTER, textColor=white)
sTD    = S(fontName="DJ", fontSize=7.8, leading=9.5, alignment=TA_CENTER)
sTDL   = S(fontName="DJ", fontSize=7.8, leading=9.5, alignment=TA_LEFT)

def inline(t):
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<!\w)\[(\d+)\](?!\()", lambda m: f'<link href="#ref{m.group(1)}" color="#1565C0">[{m.group(1)}]</link>', t)
    return t

def table_flow(rows):
    header = [Paragraph(inline(c), sTH) for c in rows[0]]
    data = [header] + [[Paragraph(inline(c), sTDL if i == 0 else sTD) for i, c in enumerate(r)] for r in rows[1:]]
    ncol = len(rows[0]); w0 = 2.2*inch; rest = (6.9*inch - w0)/(ncol-1)
    t = Table(data, colWidths=[w0]+[rest]*(ncol-1))
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), HEAD), ("ROWBACKGROUNDS", (0,1), (-1,-1), [white, ALT]),
        ("GRID", (0,0), (-1,-1), 0.4, RULE), ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING", (0,0), (-1,-1), 2.5), ("BOTTOMPADDING", (0,0), (-1,-1), 2.5),
        ("LEFTPADDING", (0,0), (-1,-1), 4), ("RIGHTPADDING", (0,0), (-1,-1), 4)]))
    return t

def fig_flow(name, w=6.7*inch):
    p = FIGDIR / name
    return Image(str(p), width=w, height=w*0.52, kind="proportional") if p.exists() else Spacer(1,1)

def build():
    lines = MD.read_text(encoding="utf-8").split("\n")
    story = []; i = 0; tbl_count = 0; in_refs = False
    # title + author
    story.append(Paragraph(inline(lines[0].lstrip("# ")), sTitle))
    story.append(Paragraph(inline(lines[2].replace("**","")), sAuth))
    story.append(HRFlowable(width="100%", thickness=0.6, color=RULE, spaceAfter=6))
    i = 3
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("## "):
            h = ln[3:].strip()
            in_refs = h.lower().startswith("references")
            story.append(Paragraph(inline(h), sH)); i += 1; continue
        if ln.startswith("# "):
            i += 1; continue
        if ln.strip() == "---":
            i += 1; continue
        if ln.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not re.match(r"^[-:\s|]+$", lines[i].strip().strip("|")):
                    block.append(cells)
                i += 1
            story.append(Spacer(1,3)); story.append(table_flow(block)); story.append(Spacer(1,11))
            tbl_count += 1
            if tbl_count == 1: story += [Spacer(1,6), fig_flow("fig_cg1_collapse.png"),
                Paragraph("Figure 1. In-distribution vs. mean unseen-generator AUC (error bars: 95% bootstrap CI). The 2-D spectrum detector falls from 0.795 to 0.523 — its CI includes chance; the CNN falls from 0.949 to 0.790; only the frozen-CLIP probe holds (0.917).", sCap)]
            if tbl_count == 2: story += [Spacer(1,6), fig_flow("fig_cg2_pergen.png"),
                Paragraph("Figure 2. Per-generator unseen AUC. The CNN (red) reaches chance on Stable Diffusion 2; the frozen-CLIP probe (green) generalizes; the one-class model (purple) is weaker on average but never collapses below 0.61.", sCap)]
            if tbl_count == 3: story += [Spacer(1,6), fig_flow("fig_cg3_diversity.png"),
                Paragraph("Figure 3. Cross-generator accuracy vs. training-generator diversity. With 13 seen generators (leave-one-out) the trainable detectors recover sharply (ResNet18 0.75→0.88, CLIP 0.92→0.96) while the hand-crafted detectors stay weak and the one-class model is unchanged.", sCap)]
            continue
        if not ln.strip():
            i += 1; continue
        # reference line?
        m = re.match(r"^\[(\d+)\]\s+(.*)", ln)
        if in_refs and m:
            story.append(AnchorFlowable(f"ref{m.group(1)}"))
            story.append(Paragraph(f"[{m.group(1)}] " + inline(m.group(2)), sRef)); i += 1; continue
        # abstract paragraph styling
        story.append(Paragraph(inline(ln), sBody))
        i += 1
    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.8*inch, rightMargin=0.8*inch,
                            topMargin=0.8*inch, bottomMargin=0.8*inch, title="Cross-Generator AI-Image Detection")
    try:
        with open(OUT, "ab"): pass
    except PermissionError:
        pass
    doc.build(story)
    print("PDF written:", OUT)

if __name__ == "__main__":
    build()
