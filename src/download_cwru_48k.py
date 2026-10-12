"""
Downloads the CWRU 48k Drive End Bearing Fault dataset (all 4 load conditions)
plus Normal Baseline data, using the official Case Western Reserve University
Bearing Data Center file IDs.

IMPORTANT: Test this on ONE file before running the whole batch. The file-ID
mapping below is verified against the current official page structure
(https://engineering.case.edu/bearingdatacenter/), but domains have changed
before, so a quick sanity check first is worth it.

Usage:
    pip install requests
    python download_cwru_48k.py
"""

import os
import time
import requests

# Output folder (organized by fault type / load)
OUT_DIR = "CWRU_48k_data"

# Verified live on 2026-09-08 by fetching the official page directly.
BASE_URLS = [
    "https://engineering.case.edu/sites/default/files/{id}.mat",
]

# label -> {load(HP) : file_id}
# RPM per load: 0HP=1797, 1HP=1772, 2HP=1750, 3HP=1730
FILES = {
    "Normal":            {0: 97, 1: 98, 2: 99, 3: 100},
    "0.007-InnerRace":   {0: 109, 1: 110, 2: 111, 3: 112},
    "0.007-Ball":        {0: 122, 1: 123, 2: 124, 3: 125},
    "0.007-OuterRace6":  {0: 135, 1: 136, 2: 137, 3: 138},
    "0.007-OuterRace3":  {0: 148, 1: 149, 2: 150, 3: 151},
    "0.007-OuterRace12": {0: 161, 1: 162, 2: 163, 3: 164},
    "0.014-InnerRace":   {0: 174, 1: 175, 2: 176, 3: 177},
    "0.014-Ball":        {0: 189, 1: 190, 2: 191, 3: 192},
    "0.014-OuterRace6":  {0: 201, 1: 202, 2: 203, 3: 204},
    "0.021-InnerRace":   {0: 213, 1: 214, 2: 215, 3: 217},  # note: 216 skipped officially
    "0.021-Ball":        {0: 226, 1: 227, 2: 228, 3: 229},
    "0.021-OuterRace6":  {0: 238, 1: 239, 2: 240, 3: 241},
    "0.021-OuterRace3":  {0: 250, 1: 251, 2: 252, 3: 253},
    "0.021-OuterRace12": {0: 262, 1: 263, 2: 264, 3: 265},
}

RPM_FOR_LOAD = {0: 1797, 1: 1772, 2: 1750, 3: 1730}


HEADERS = {"User-Agent": "Mozilla/5.0 (research download script)"}


def download_one(file_id, dest_path, retries=3, delay=2):
    for attempt in range(1, retries + 1):
        for base in BASE_URLS:
            url = base.format(id=file_id)
            try:
                r = requests.get(url, timeout=20, headers=HEADERS)
                if r.status_code == 200 and len(r.content) > 1000:  # sanity check on size
                    with open(dest_path, "wb") as f:
                        f.write(r.content)
                    return True, url
            except requests.RequestException:
                pass
        if attempt < retries:
            time.sleep(delay)  # brief pause before retrying this same file
    return False, None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    failures = []

    for label, loads in FILES.items():
        for load, file_id in loads.items():
            rpm = RPM_FOR_LOAD[load]
            fname = f"{label}_load{load}_{rpm}rpm_id{file_id}.mat"
            dest = os.path.join(OUT_DIR, fname)

            if os.path.exists(dest):
                print(f"SKIP  (already downloaded): {fname}")
                continue

            ok, used_url = download_one(file_id, dest)
            if ok:
                print(f"OK    {fname}  <- {used_url}")
            else:
                print(f"FAIL  {fname}  (tried id {file_id})")
                failures.append((label, load, file_id))

            time.sleep(1.0)  # be a bit more polite between different files

    print("\n--- Summary ---")
    print(f"Failed: {len(failures)}")
    for f in failures:
        print("  ", f)
    if failures:
        print("\nFor any failures, download manually from:")
        print("https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data")


if __name__ == "__main__":
    main()