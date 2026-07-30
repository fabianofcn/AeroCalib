"""
Converte CUDA_SETUP.md em PDF formatado para a equipe de TI.
Uso: .venv\Scripts\python.exe gerar_pdf.py
"""

import re
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Preformatted,
    Table, TableStyle, HRFlowable, ListFlowable, ListItem,
)
from reportlab.lib.enums import TA_LEFT

# ── Cores e estilos ────────────────────────────────────────────────────────────
NAVY   = colors.HexColor("#1a3a5c")
GREEN  = colors.HexColor("#76b900")
DARK   = colors.HexColor("#1a1a1a")
GRAY   = colors.HexColor("#888888")
CODE_BG= colors.HexColor("#1e1e1e")
CODE_FG= colors.HexColor("#d4d4d4")
NOTE_BG= colors.HexColor("#fff8e1")
NOTE_BD= colors.HexColor("#ffc107")
ROW_BG = colors.HexColor("#f4f6fa")

base = getSampleStyleSheet()

def S(name, **kw):
    """Cria ParagraphStyle derivando do 'Normal' base."""
    return ParagraphStyle(name, parent=base["Normal"], **kw)

styles = {
    "h1": S("h1", fontSize=18, textColor=NAVY, spaceAfter=6, spaceBefore=0,
             fontName="Helvetica-Bold", borderPadding=(0,0,4,0)),
    "h2": S("h2", fontSize=13, textColor=NAVY, spaceAfter=4, spaceBefore=16,
             fontName="Helvetica-Bold"),
    "h3": S("h3", fontSize=11, textColor=DARK, spaceAfter=3, spaceBefore=10,
             fontName="Helvetica-Bold"),
    "h4": S("h4", fontSize=10.5, textColor=colors.HexColor("#555555"),
             spaceAfter=2, spaceBefore=8, fontName="Helvetica-BoldOblique"),
    "body": S("body", fontSize=10.5, textColor=DARK, spaceAfter=3,
              leading=15, fontName="Helvetica"),
    "note": S("note", fontSize=10, textColor=colors.HexColor("#5a4000"),
              spaceAfter=2, leading=14, fontName="Helvetica",
              backColor=NOTE_BG, leftIndent=8, borderPadding=4),
    "meta": S("meta", fontSize=9.5, textColor=GRAY, spaceAfter=1,
              fontName="Helvetica-Oblique"),
}

def inline(text: str) -> str:
    """Converte bold e inline-code Markdown para tags ReportLab."""
    text = re.sub(r"\*\*([^*]+)\*\*", r'<b>\1</b>', text)
    text = re.sub(r"`([^`]+)`",
                  r'<font name="Courier" color="#c7254e" backColor="#eef0f3"> \1 </font>',
                  text)
    return text


def parse_md(md: str):
    """Parseia o Markdown e devolve lista de flowables ReportLab."""
    flowables = []
    lines = md.splitlines()
    i = 0

    while i < len(lines):
        line = lines[i]

        # ── Bloco de código ────────────────────────────────────────────────────
        if line.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code_lines.append(lines[i])
                i += 1
            code_text = "\n".join(code_lines)
            pre_style = ParagraphStyle(
                "code_block", fontName="Courier", fontSize=8.5,
                textColor=CODE_FG, backColor=CODE_BG,
                leading=13, spaceAfter=6, spaceBefore=4,
                leftIndent=10, rightIndent=10, borderPadding=8,
            )
            flowables.append(Preformatted(code_text, pre_style))
            i += 1
            continue

        # ── Linha horizontal ───────────────────────────────────────────────────
        if re.match(r"^---+$", line.strip()):
            flowables.append(HRFlowable(width="100%", thickness=0.5,
                                         color=colors.HexColor("#ddddee"),
                                         spaceAfter=6, spaceBefore=6))
            i += 1
            continue

        # ── Tabela ─────────────────────────────────────────────────────────────
        if "|" in line and line.strip().startswith("|"):
            table_lines = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            rows = []
            is_header = True
            for tl in table_lines:
                cells = [c.strip() for c in tl.strip().strip("|").split("|")]
                if all(re.match(r"^[-:]+$", c) for c in cells):
                    continue
                rows.append(cells)
            if rows:
                col_count = len(rows[0])
                col_widths = [16.5 * cm / col_count] * col_count
                tbl = Table(rows, colWidths=col_widths)
                tbl_style = TableStyle([
                    ("BACKGROUND",  (0,0), (-1,0),  NAVY),
                    ("TEXTCOLOR",   (0,0), (-1,0),  colors.white),
                    ("FONTNAME",    (0,0), (-1,0),  "Helvetica-Bold"),
                    ("FONTSIZE",    (0,0), (-1,-1), 9),
                    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, ROW_BG]),
                    ("GRID",        (0,0), (-1,-1), 0.4, colors.HexColor("#ddddee")),
                    ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
                    ("TOPPADDING",  (0,0), (-1,-1), 5),
                    ("BOTTOMPADDING",(0,0),(-1,-1), 5),
                    ("LEFTPADDING", (0,0), (-1,-1), 7),
                ])
                tbl.setStyle(tbl_style)
                flowables.append(Spacer(1, 4))
                flowables.append(tbl)
                flowables.append(Spacer(1, 6))
            continue

        # ── Blockquote ─────────────────────────────────────────────────────────
        if line.startswith("> "):
            note_lines = []
            while i < len(lines) and lines[i].startswith("> "):
                note_lines.append(lines[i][2:])
                i += 1
            text = " ".join(note_lines)
            text = inline(text)
            note_tbl = Table([[Paragraph(text, styles["note"])]],
                              colWidths=[16.5*cm])
            note_tbl.setStyle(TableStyle([
                ("LEFTPADDING",  (0,0),(0,0), 10),
                ("RIGHTPADDING", (0,0),(0,0), 8),
                ("TOPPADDING",   (0,0),(0,0), 6),
                ("BOTTOMPADDING",(0,0),(0,0), 6),
                ("BACKGROUND",   (0,0),(0,0), NOTE_BG),
                ("LINEBEFORE",   (0,0),(0,0), 4, NOTE_BD),
                ("ROUNDEDCORNERS",(0,0),(0,0), 3),
            ]))
            flowables.append(note_tbl)
            flowables.append(Spacer(1, 4))
            continue

        # ── Títulos ────────────────────────────────────────────────────────────
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            level = len(m.group(1))
            title = m.group(2)
            key = f"h{level}"
            if level == 1:
                flowables.append(Paragraph(title, styles["h1"]))
                flowables.append(HRFlowable(width="100%", thickness=2,
                                             color=NAVY, spaceAfter=8))
            elif level == 2:
                flowables.append(Spacer(1, 6))
                accent = Table([[Paragraph(title, styles["h2"])]],
                                colWidths=[16.5*cm])
                accent.setStyle(TableStyle([
                    ("LINEBEFORE", (0,0),(0,0), 4, GREEN),
                    ("LEFTPADDING",(0,0),(0,0), 8),
                    ("TOPPADDING", (0,0),(0,0), 2),
                    ("BOTTOMPADDING",(0,0),(0,0),2),
                ]))
                flowables.append(accent)
            else:
                flowables.append(Paragraph(title, styles.get(key, styles["h3"])))
            i += 1
            continue

        # ── Lista numerada ─────────────────────────────────────────────────────
        if re.match(r"^\d+\.\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i]):
                content = re.sub(r"^\d+\.\s+", "", lines[i])
                items.append(ListItem(Paragraph(inline(content), styles["body"]),
                                      leftIndent=20))
                i += 1
            flowables.append(ListFlowable(items, bulletType="1",
                                           start=1, leftIndent=10,
                                           bulletFontSize=10))
            continue

        # ── Lista não-ordenada ─────────────────────────────────────────────────
        if re.match(r"^(\s*)[-*]\s+", line):
            items = []
            while i < len(lines) and re.match(r"^(\s*)[-*]\s+", lines[i]):
                content = re.sub(r"^(\s*)[-*]\s+", "", lines[i])
                items.append(ListItem(Paragraph(inline(content), styles["body"]),
                                      leftIndent=20))
                i += 1
            flowables.append(ListFlowable(items, bulletType="bullet",
                                           bulletColor=GREEN, leftIndent=10,
                                           bulletFontSize=8))
            continue

        # ── Linha de metadados (negrito: valor) ────────────────────────────────
        if re.match(r"^\*\*[^*]+\*\*:", line):
            flowables.append(Paragraph(inline(line), styles["body"]))
            i += 1
            continue

        # ── Linha vazia ────────────────────────────────────────────────────────
        if line.strip() == "":
            flowables.append(Spacer(1, 4))
            i += 1
            continue

        # ── Parágrafo normal ───────────────────────────────────────────────────
        flowables.append(Paragraph(inline(line), styles["body"]))
        i += 1

    return flowables


# ── Leitura e geração ──────────────────────────────────────────────────────────
md_path  = Path(__file__).parent / "CUDA_SETUP.md"
out_path = Path(__file__).parent / "CUDA_SETUP_AeroCalib.pdf"
md_text  = md_path.read_text(encoding="utf-8")

doc = SimpleDocTemplate(
    str(out_path),
    pagesize=A4,
    leftMargin=2*cm, rightMargin=2*cm,
    topMargin=2*cm,  bottomMargin=2*cm,
    title="Guia CUDA — AeroCalib",
    author="AeroCalib",
)

def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRAY)
    canvas.drawRightString(A4[0] - 2*cm, 1.2*cm,
                           f"Página {doc.page}")
    canvas.drawString(2*cm, 1.2*cm, "AeroCalib — Guia de Configuração GPU/CUDA")
    canvas.restoreState()

flowables = parse_md(md_text)
doc.build(flowables, onFirstPage=on_page, onLaterPages=on_page)
print(f"PDF gerado: {out_path}")



