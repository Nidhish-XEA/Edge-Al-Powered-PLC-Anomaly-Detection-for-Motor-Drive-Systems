"""Stage 2a: dump text of every PDF in the extracted dataset.
Run:  pip install pypdf   then   python src/extract_pdf_text.py
Writes results/inspection/pdf_text/<folder>__<pdf>.txt
"""
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(r"D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection")
EXTRACTED = ROOT / "data" / "extracted" / "paderborn"
OUT = ROOT / "results" / "inspection" / "pdf_text"
OUT.mkdir(parents=True, exist_ok=True)

pdfs = sorted(EXTRACTED.rglob("*.pdf"))
print(f"{len(pdfs)} PDFs (expected 64)")
empty = []
for p in pdfs:
    try:
        r = PdfReader(str(p))
        text = "\n".join((pg.extract_text() or "") for pg in r.pages)
    except Exception as e:  # noqa: BLE001
        print("ERR", p.name, repr(e))
        continue
    (OUT / f"{p.parent.name}__{p.stem}.txt").write_text(text, encoding="utf-8")
    if len(text.strip()) < 50:
        empty.append(p.name)
print("PDFs with (almost) no extractable text:", len(empty), empty[:10])

print("\nPDF names in K001 and KA08:")
for f in ("K001", "KA08"):
    for p in sorted((EXTRACTED / f).rglob("*.pdf")):
        print(" ", p.relative_to(EXTRACTED))

sample = sorted(OUT.glob("K001__*.txt"))
if sample:
    print("\n--- first 60 lines of", sample[0].name)
    print("\n".join(sample[0].read_text(encoding="utf-8").splitlines()[:60]))