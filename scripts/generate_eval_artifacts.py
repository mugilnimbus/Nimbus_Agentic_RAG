"""Rebuild the deterministic DOCX and PDF fixtures under eval_data/sources."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import fitz
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "eval_data" / "sources"
FIXED_TIME = datetime(2027, 1, 1, tzinfo=timezone.utc)


def set_run_font(
    run, *, name: str = "Calibri", size: float = 11, color: str = "000000",
    bold: bool = False, italic: bool = False,
) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    run.bold = bold
    run.italic = italic


def set_cell_margins(cell, *, top: int = 80, start: int = 120, bottom: int = 80, end: int = 120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for edge, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_table_geometry(table, widths_dxa: list[int], indent_dxa: int = 120) -> None:
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths_dxa)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.first_child_found_in("w:tblInd")
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(indent_dxa))
    tbl_ind.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        column = OxmlElement("w:gridCol")
        column.set(qn("w:w"), str(width))
        grid.append(column)
    for row in table.rows:
        for index, (cell, width) in enumerate(zip(row.cells, widths_dxa)):
            tc_w = cell._tc.get_or_add_tcPr().first_child_found_in("w:tcW")
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                cell._tc.get_or_add_tcPr().append(tc_w)
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")
            cell.width = Inches(width / 1440)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)


def build_docx() -> Path:
    output = SOURCES / "16_release_brief.docx"
    document = Document()
    section = document.sections[0]
    section.start_type = WD_SECTION.NEW_PAGE
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = section.right_margin = section.bottom_margin = section.left_margin = Inches(1)
    section.header_distance = section.footer_distance = Inches(0.492)

    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1
    for style_name, size, color, before, after in (
        ("Heading 1", 16, "2E74B5", 16, 8),
        ("Heading 2", 13, "2E74B5", 12, 6),
        ("Heading 3", 12, "1F4D78", 8, 4),
    ):
        style = document.styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    core = document.core_properties
    core.title = "Project Tern Release Brief"
    core.subject = "Nimbus deterministic DOCX ingestion fixture"
    core.author = "Nimbus Evaluation"
    core.created = FIXED_TIME
    core.modified = FIXED_TIME

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    header.paragraph_format.space_after = Pt(0)
    set_run_font(header.add_run("RELEASE BRIEF  |  NIMBUS EVALUATION FIXTURE"), size=8.5, color="6B7280", bold=True)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.paragraph_format.space_before = Pt(0)
    set_run_font(footer.add_run("Project Tern  |  TERN-RISK-073"), size=8.5, color="6B7280")

    kicker = document.add_paragraph()
    kicker.paragraph_format.space_after = Pt(3)
    set_run_font(kicker.add_run("PRODUCT RELEASE"), size=9, color="2E74B5", bold=True)
    title = document.add_paragraph()
    title.paragraph_format.space_after = Pt(4)
    set_run_font(title.add_run("Project Tern Release Brief"), size=23, bold=True)
    subtitle = document.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(16)
    set_run_font(
        subtitle.add_run("Launch decision, ownership, milestones, and pause criteria"),
        size=13, color="4B5563",
    )

    document.add_heading("Release decision", level=1)
    document.add_paragraph(
        "Project Tern launches on 14 October 2027. Mira Chen owns the release and "
        "coordinates the final go/no-go review. The stable reference marker for "
        "this brief is TERN-RISK-073."
    )

    document.add_heading("Milestones", level=1)
    table = document.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.style = "Table Grid"
    headers = ["Milestone", "Owner", "Date", "Exit condition"]
    for cell, text in zip(table.rows[0].cells, headers):
        set_cell_shading(cell, "F2F4F7")
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_after = Pt(0)
        set_run_font(paragraph.add_run(text), size=9.5, bold=True)
    rows = [
        ("Candidate freeze", "Build team", "30 Sep 2027", "All release checks green"),
        ("Go/no-go review", "Mira Chen", "12 Oct 2027", "Risk score below threshold"),
        ("Production launch", "Release team", "14 Oct 2027", "Owner approval recorded"),
    ]
    for values in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, values):
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            set_run_font(paragraph.add_run(text), size=9.5)
    set_table_geometry(table, [2160, 1800, 1800, 3600])

    document.add_heading("Pause criterion", level=1)
    callout = document.add_paragraph()
    callout.paragraph_format.left_indent = Inches(0.16)
    callout.paragraph_format.right_indent = Inches(0.16)
    callout.paragraph_format.space_before = Pt(4)
    callout.paragraph_format.space_after = Pt(8)
    set_run_font(callout.add_run("PAUSE THE ROLLOUT: "), bold=True, color="9B1C1C")
    set_run_font(
        callout.add_run(
            "If the composite release risk score reaches or exceeds 0.73, stop "
            "deployment and return the decision to Mira Chen."
        ),
        color="1F2937",
    )

    document.add_heading("Acceptance checks", level=1)
    for text in (
        "The rollback package has been restored in the staging environment.",
        "The customer notice has legal approval.",
        "Telemetry dashboards show the Tern release marker.",
    ):
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(6)
        paragraph.paragraph_format.line_spacing = 1.167
        paragraph.paragraph_format.left_indent = Inches(0.5)
        paragraph.paragraph_format.first_line_indent = Inches(-0.25)
        set_run_font(paragraph.add_run(text))

    document.save(str(output))
    return output


def pdf_text(page, point, text: str, *, size: float = 10.5, color=(0.12, 0.15, 0.2), font="helv") -> float:
    rect = fitz.Rect(point[0], point[1], 540, 760)
    return page.insert_textbox(rect, text, fontsize=size, fontname=font, color=color, lineheight=1.25)


def build_pdf() -> Path:
    output = SOURCES / "17_field_guide.pdf"
    document = fitz.open()
    metadata = {
        "title": "Borealis Pump Field Guide",
        "author": "Nimbus Evaluation",
        "subject": "Deterministic PDF ingestion fixture",
        "keywords": "BRL-160 Borealis calibration torque",
        "creationDate": "D:20270101000000Z",
        "modDate": "D:20270101000000Z",
    }
    document.set_metadata(metadata)
    page = document.new_page(width=612, height=792)

    page.draw_rect(fitz.Rect(54, 48, 558, 118), color=(0.13, 0.29, 0.47), fill=(0.94, 0.96, 0.98))
    page.insert_text((72, 75), "FIELD GUIDE", fontsize=9, fontname="hebo", color=(0.18, 0.45, 0.70))
    page.insert_text((72, 103), "Borealis Pump Calibration", fontsize=23, fontname="hebo", color=(0.08, 0.18, 0.30))
    page.insert_text((72, 137), "Reference BRL-160-T42  |  Revision 3", fontsize=10, color=(0.35, 0.39, 0.45))

    y = 178
    page.insert_text((72, y), "1. Service interval", fontsize=15, fontname="hebo", color=(0.18, 0.45, 0.70))
    y += 26
    pdf_text(
        page, (72, y),
        "Calibrate the Borealis circulation pump every 160 operating hours. "
        "The procedure reference is BRL-160. The hour counter is read from the "
        "local controller, not from the remote dashboard.",
    )
    y += 82
    page.insert_text((72, y), "2. Coupling inspection", fontsize=15, fontname="hebo", color=(0.18, 0.45, 0.70))
    y += 26
    pdf_text(
        page, (72, y),
        "Isolate the pump and confirm zero pressure. Inspect the flexible "
        "coupling for cracks. Tighten each coupling bolt to 42 N m using a "
        "calibrated torque wrench, following a diagonal pattern.",
    )

    y += 94
    page.insert_text((72, y), "3. Calibration readings", fontsize=15, fontname="hebo", color=(0.18, 0.45, 0.70))
    y += 20
    x_positions = [72, 240, 390, 520]
    headers = ["Step", "Target", "Tolerance"]
    page.draw_rect(fitz.Rect(72, y, 540, y + 28), color=(0.65, 0.70, 0.75), fill=(0.90, 0.93, 0.96))
    for index, header in enumerate(headers):
        page.insert_text((x_positions[index] + 7, y + 19), header, fontsize=9.5, fontname="hebo")
    data = [
        ("Zero point", "0.00 bar", "+/- 0.02 bar"),
        ("Reference flow", "80 L/min", "+/- 2 L/min"),
        ("Vibration", "< 2.4 mm/s", "hard limit"),
    ]
    for row_index, values in enumerate(data):
        top = y + 28 + row_index * 30
        page.draw_rect(fitz.Rect(72, top, 540, top + 30), color=(0.75, 0.78, 0.82))
        for index, value in enumerate(values):
            page.insert_text((x_positions[index] + 7, top + 20), value, fontsize=9.5)
    for boundary in (72, 240, 390, 540):
        page.draw_line((boundary, y), (boundary, y + 118), color=(0.75, 0.78, 0.82))

    y += 154
    page.insert_text((72, y), "4. Completion", fontsize=15, fontname="hebo", color=(0.18, 0.45, 0.70))
    y += 26
    pdf_text(
        page, (72, y),
        "Record the hour counter, measured flow, vibration, technician name, "
        "and torque-wrench serial number. Return the isolator to service only "
        "after the completion record is signed.",
    )
    page.draw_line((54, 748), (558, 748), color=(0.75, 0.78, 0.82))
    page.insert_text((72, 767), "Nimbus evaluation fixture  |  Borealis field operations", fontsize=8.5, color=(0.40, 0.43, 0.48))

    document.save(output, garbage=4, deflate=True)
    document.close()
    return output


def main() -> int:
    SOURCES.mkdir(parents=True, exist_ok=True)
    for path in (build_docx(), build_pdf()):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
