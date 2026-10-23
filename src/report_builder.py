"""Script to generate the complete, professional academic project report in Word (.docx).

Document: FINAL_PROJECT_REPORT.docx
Covers all 18 chapters, preliminary pages, references, and appendices.
Based strictly on the verified codebase, empirical data, and outputs.
"""
from __future__ import annotations

import os
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

ROOT = Path(__file__).resolve().parents[1]
DOCX_OUT = ROOT / "FINAL_PROJECT_REPORT.docx"
FIG_TIMELINES = ROOT / "results" / "figures" / "anomaly_timelines_demo.png"
FIG_BARCHART = ROOT / "results" / "figures" / "p2_bearing_anomaly_detection_rates.png"


def set_cell_background(cell, fill_hex: str) -> None:
    tcPr = cell._element.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top: int = 120, bottom: int = 120, left: int = 150, right: int = 150) -> None:
    tcPr = cell._element.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)


def set_table_borders(table, color: str = "CCCCCC") -> None:
    tblPr = table._element.xpath('w:tblPr')
    if tblPr:
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
            f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="2B4C7E"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
            f'<w:insideV w:val="none"/>'
            f'<w:left w:val="none"/>'
            f'<w:right w:val="none"/>'
            f'</w:tblBorders>'
        )
        tblPr[0].append(borders)


class ReportBuilder:
    def __init__(self) -> None:
        self.doc = docx.Document()
        self._setup_page_layout()

    def _setup_page_layout(self) -> None:
        for section in self.doc.sections:
            section.page_width = Inches(8.27)   # A4
            section.page_height = Inches(11.69) # A4
            section.top_margin = Inches(1.0)
            section.bottom_margin = Inches(1.0)
            section.left_margin = Inches(1.0)
            section.right_margin = Inches(1.0)

        # Base style: Times New Roman, 12pt
        normal_style = self.doc.styles['Normal']
        normal_style.font.name = 'Times New Roman'
        normal_style.font.size = Pt(12)
        normal_style.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
        normal_style.paragraph_format.line_spacing = 1.3
        normal_style.paragraph_format.space_after = Pt(6)

    def add_p(self, text: str, bold_prefix: str | None = None, italic: bool = False, align=WD_ALIGN_PARAGRAPH.JUSTIFY) -> None:
        p = self.doc.add_paragraph()
        p.alignment = align
        if bold_prefix:
            r_bold = p.add_run(bold_prefix)
            r_bold.bold = True
            r_bold.font.name = 'Times New Roman'
            r_bold.font.size = Pt(12)
            r_bold.font.color.rgb = RGBColor(0x1A, 0x2E, 0x4D)
        r = p.add_run(text)
        r.italic = italic
        r.font.name = 'Times New Roman'
        r.font.size = Pt(12)
        r.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.space_after = Pt(6)

    def add_bullet(self, text: str, bold_prefix: str | None = None) -> None:
        p = self.doc.add_paragraph(style='List Bullet')
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if bold_prefix:
            r_bold = p.add_run(bold_prefix)
            r_bold.bold = True
            r_bold.font.name = 'Times New Roman'
            r_bold.font.size = Pt(12)
            r_bold.font.color.rgb = RGBColor(0x1A, 0x2E, 0x4D)
        r = p.add_run(text)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(12)
        r.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
        p.paragraph_format.line_spacing = 1.2
        p.paragraph_format.space_after = Pt(4)

    def add_h1(self, text: str, page_break: bool = True) -> None:
        if page_break:
            self.doc.add_page_break()
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(text)
        r.bold = True
        r.font.name = 'Times New Roman'
        r.font.size = Pt(16)
        r.font.color.rgb = RGBColor(0x15, 0x31, 0x5B)
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(10)
        p.paragraph_format.keep_with_next = True

    def add_h2(self, text: str) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(text)
        r.bold = True
        r.font.name = 'Times New Roman'
        r.font.size = Pt(14)
        r.font.color.rgb = RGBColor(0x23, 0x49, 0x7E)
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True

    def add_h3(self, text: str) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(text)
        r.bold = True
        r.font.name = 'Times New Roman'
        r.font.size = Pt(12.5)
        r.font.color.rgb = RGBColor(0x2E, 0x5B, 0x88)
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True

    def add_callout(self, text: str, title: str = "OPERATIONAL BOUNDARY NOTICE") -> None:
        table = self.doc.add_table(rows=1, cols=1)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = table.cell(0, 0)
        cell.width = Inches(6.27)
        set_cell_background(cell, "F0F4F8")
        set_cell_margins(cell, top=140, bottom=140, left=180, right=180)

        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(2)
        r_t = p.add_run(f"[{title}] ")
        r_t.bold = True
        r_t.font.name = 'Times New Roman'
        r_t.font.size = Pt(10.5)
        r_t.font.color.rgb = RGBColor(0x0C, 0x2A, 0x54)

        r = p.add_run(text)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10.5)
        r.font.color.rgb = RGBColor(0x22, 0x33, 0x44)

        tcPr = cell._element.get_or_add_tcPr()
        borders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:top w:val="none"/>'
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="1A447A"/>'
            f'<w:bottom w:val="none"/>'
            f'<w:right w:val="none"/>'
            f'</w:tcBorders>'
        )
        tcPr.append(borders)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(4)

    def add_table(self, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None) -> None:
        table = self.doc.add_table(rows=len(rows) + 1, cols=len(headers))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(table, "D0D7DE")

        # Header row
        hdr_row = table.rows[0]
        tblHeader = parse_xml(f'<w:tblHeader {nsdecls("w")}/>')
        hdr_row._tr.get_or_add_trPr().append(tblHeader)

        for i, h in enumerate(headers):
            cell = hdr_row.cells[i]
            set_cell_background(cell, "1A3A68")
            set_cell_margins(cell, top=120, bottom=120, left=140, right=140)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(h)
            r.bold = True
            r.font.name = 'Times New Roman'
            r.font.size = Pt(10.5)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        # Data rows
        for r_idx, row_data in enumerate(rows):
            row = table.rows[r_idx + 1]
            bg_color = "F9FBFC" if (r_idx % 2 == 1) else "FFFFFF"
            for c_idx, val in enumerate(row_data):
                cell = row.cells[c_idx]
                set_cell_background(cell, bg_color)
                set_cell_margins(cell, top=80, bottom=80, left=120, right=120)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (c_idx > 0 and len(val) < 25) else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.15
                r = p.add_run(val)
                r.font.name = 'Times New Roman'
                r.font.size = Pt(10)
                r.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

        if col_widths and len(col_widths) == len(headers):
            for row in table.rows:
                for i, w in enumerate(col_widths):
                    row.cells[i].width = w if hasattr(w, 'emu') else Inches(w)

        self.doc.add_paragraph().paragraph_format.space_after = Pt(6)

    def add_equation(self, eq_text: str, eq_num: str | None = None) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(eq_text)
        r.font.name = 'Consolas'
        r.font.size = Pt(11)
        r.font.color.rgb = RGBColor(0x0C, 0x2A, 0x54)
        r.bold = True
        if eq_num:
            r_num = p.add_run(f"    [{eq_num}]")
            r_num.font.name = 'Times New Roman'
            r_num.font.size = Pt(10)
            r_num.font.color.rgb = RGBColor(0x55, 0x66, 0x77)
            r_num.bold = False

    def add_figure(self, img_path: Path, caption: str, width_in: float = 6.0) -> None:
        if not img_path.exists():
            self.add_p(f"[FIGURE NOT FOUND AT {img_path}]", italic=True)
            return
        p_img = self.doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(8)
        p_img.paragraph_format.space_after = Pt(2)
        p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

        p_cap = self.doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_after = Pt(8)
        r_cap = p_cap.add_run(caption)
        r_cap.font.name = 'Times New Roman'
        r_cap.font.size = Pt(10)
        r_cap.italic = True
        r_cap.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    def save(self, out_path: Path) -> None:
        self.doc.save(str(out_path))
        print(f"Successfully generated report at: {out_path}")
