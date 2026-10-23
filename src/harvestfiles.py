"""Stage 2b: pull damage-related lines from all 32 bearing profiles.
Run:  python src/harvest_labels.py
Reads  results/inspection/pdf_text/<B>__<B>.txt  (made by the PDF script)
Writes results/inspection/labels_raw.txt  (full profile text, all bearings)
Prints only damage-related lines per bearing.
"""
import re
from pathlib import Path

ROOT = Path(r"D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection")
TXT = ROOT / "results" / "inspection" / "pdf_text"
OUT = ROOT / "results" / "inspection" / "labels_raw.txt"

KEYS = re.compile(
    r"damage|extent|characteristic|arrangement|combination|location|"
    r"inner|outer|pitting|indentation|fatigue|plastic|deform|"
    r"drill|edm|electr|engrav|level|origin|comment|failure|wear",
    re.IGNORECASE)

profiles = sorted(p for p in TXT.glob("*.txt")
                  if not p.stem.split("__")[1].startswith("measuring_log")
                  and p.stem.split("__")[0] == p.stem.split("__")[1])
print(f"{len(profiles)} bearing profiles found (expected 32)\n")

full = []
for p in profiles:
    code = p.stem.split("__")[0]
    lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    full.append(f"##### {code}\n" + "\n".join(lines) + "\n")
    hits = [l for l in lines if KEYS.search(l)]
    print(f"## {code}")
    for l in hits[:14]:
        print("   ", l)
OUT.write_text("\n".join(full), encoding="utf-8")
print("\nfull text saved to", OUT)