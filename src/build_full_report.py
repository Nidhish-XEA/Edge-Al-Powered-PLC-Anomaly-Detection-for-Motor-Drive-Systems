'''"""Master Report Generator for the Academic Project Report.

Assembles the complete report:
- Preliminary Pages (Title, Certificate, Declaration, Acknowledgements, Abstract, TOC, Figures, Tables, Abbreviations, Symbols)
- Chapters 1 to 6
- Chapters 7 to 12
- Chapters 13 to 18
- References (IEEE)
- Appendices A to F

Output:
- FINAL_PROJECT_REPORT.docx (in project root)
- FINAL_PROJECT_REPORT.pdf (if Word/PDF automation is supported)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.report_builder import ReportBuilder
from src.report_preliminary import build_preliminary_pages
from src.report_chapters_1_to_6 import build_chapters_1_to_6
from src.report_chapters_7_to_12 import build_chapters_7_to_12
from src.report_chapters_13_to_18 import build_chapters_13_to_18
from src.report_appendices_and_refs import build_appendices_and_refs

DOCX_OUT = ROOT / "FINAL_PROJECT_REPORT.docx"
PDF_OUT = ROOT / "FINAL_PROJECT_REPORT.pdf"


def generate_pdf(docx_path: Path, pdf_path: Path) -> bool:
    """Attempt to generate PDF from DOCX using available local converters."""
    # Try 1: docx2pdf
    try:
        from docx2pdf import convert
        print("Attempting PDF conversion via docx2pdf...")
        convert(str(docx_path), str(pdf_path))
        if pdf_path.exists():
            print(f"Successfully generated PDF via docx2pdf: {pdf_path}")
            return True
    except Exception as e:
        print(f"docx2pdf not available or failed: {e}")

    # Try 2: pywin32 com Word automation
    try:
        import win32com.client
        print("Attempting PDF conversion via Word COM automation...")
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = False
        doc = word.Documents.Open(str(docx_path.resolve()))
        # wdFormatPDF = 17
        doc.SaveAs(str(pdf_path.resolve()), FileFormat=17)
        doc.Close()
        word.Quit()
        if pdf_path.exists():
            print(f"Successfully generated PDF via Word COM: {pdf_path}")
            return True
    except Exception as e:
        print(f"Word COM automation not available or failed: {e}")

    print("Notice: No direct PDF converter is installed on this host environment.")
    print("The primary editable Word report 'FINAL_PROJECT_REPORT.docx' has been fully generated.")
    return False


def main() -> None:
    print("=" * 70)
    print("STARTING FULL ACADEMIC PROJECT REPORT GENERATION")
    print("=" * 70)

    rb = ReportBuilder()

    print("1. Assembling Preliminary Pages...")
    build_preliminary_pages(rb)

    print("2. Assembling Chapters 1 to 6...")
    build_chapters_1_to_6(rb)

    print("3. Assembling Chapters 7 to 12...")
    build_chapters_7_to_12(rb)

    print("4. Assembling Chapters 13 to 18...")
    build_chapters_13_to_18(rb)

    print("5. Assembling References and Appendices A to F...")
    build_appendices_and_refs(rb)

    print(f"6. Saving final document to: {DOCX_OUT}")
    rb.save(DOCX_OUT)

    file_size_kb = DOCX_OUT.stat().st_size / 1024.0
    print(f"Word Document Successfully Created! Size: {file_size_kb:.2f} KB")

    print("7. Checking PDF generation capability...")
    pdf_success = generate_pdf(DOCX_OUT, PDF_OUT)

    print("=" * 70)
    print("REPORT GENERATION SUMMARY:")
    print(f"- DOCX File: {DOCX_OUT} ({file_size_kb:.2f} KB)")
    print(f"- PDF File:  {PDF_OUT if pdf_success else 'Not available (no local PDF printer/converter)'}")
    print(f"- Total Sections in Word Document: {len(rb.doc.sections)}")
    print(f"- Total Paragraphs in Word Document: {len(rb.doc.paragraphs)}")
    print(f"- Total Tables in Word Document: {len(rb.doc.tables)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
'''