"""Generate a beautifully formatted Word (.docx) document summarizing the entire project.

Creates: docs/Project_Comprehensive_Guide_IEEE.docx
"""
from __future__ import annotations

from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = DOCS_DIR / "Project_Comprehensive_Guide_IEEE.docx"


def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill_hex)
    tcPr.append(shd)


def style_table(table, col_widths, hdr_bg="1F497D", alt_bg="F2F5F8"):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(table.rows):
        is_header = (i == 0)
        for j, cell in enumerate(row.cells):
            cell.width = Inches(col_widths[j])
            set_cell_background(cell, hdr_bg if is_header else (alt_bg if i % 2 == 1 else "FFFFFF"))
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.space_after = Pt(3)
                for run in p.runs:
                    run.font.name = "Calibri"
                    run.font.size = Pt(9.5 if not is_header else 10)
                    if is_header:
                        run.font.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
                    else:
                        run.font.color.rgb = RGBColor(51, 51, 51)


def create_document():
    doc = docx.Document()

    # Page Margins (1 inch all sides)
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(4)
    run_title = p_title.add_run("Edge AI-Powered PLC Anomaly Detection for Motor Drive Systems")
    run_title.font.name = "Calibri"
    run_title.font.size = Pt(22)
    run_title.font.bold = True
    run_title.font.color.rgb = RGBColor(31, 73, 125)

    # Subtitle
    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(18)
    run_sub = p_sub.add_run("Comprehensive Technical Summary, Implementation Architecture & IEEE Paper Roadmap")
    run_sub.font.name = "Calibri"
    run_sub.font.size = Pt(13)
    run_sub.font.italic = True
    run_sub.font.color.rgb = RGBColor(89, 89, 89)

    doc.add_paragraph("─" * 60).paragraph_format.space_after = Pt(14)

    # Helper for Headings
    def add_h1(text):
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(14)
        h.paragraph_format.space_after = Pt(6)
        r = h.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(15)
        r.font.bold = True
        r.font.color.rgb = RGBColor(31, 73, 125)
        return h

    def add_h2(text):
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(10)
        h.paragraph_format.space_after = Pt(4)
        r = h.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(12)
        r.font.bold = True
        r.font.color.rgb = RGBColor(79, 98, 114)
        return h

    def add_p(text, bold_prefix="", italic=False):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.font.name = "Calibri"
            rb.font.size = Pt(11)
            rb.font.bold = True
            rb.font.color.rgb = RGBColor(30, 30, 30)
        r = p.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(11)
        r.font.italic = italic
        r.font.color.rgb = RGBColor(51, 51, 51)
        return p

    def add_bullet(bold_prefix, text):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        rb = p.add_run(bold_prefix)
        rb.font.name = "Calibri"
        rb.font.size = Pt(11)
        rb.font.bold = True
        rb.font.color.rgb = RGBColor(30, 30, 30)
        r = p.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(11)
        r.font.color.rgb = RGBColor(51, 51, 51)
        return p

    # 1. Executive Summary
    add_h1("1. Executive Summary & Research Motivation")
    add_p(
        "Modern industrial automation relies on Programmable Logic Controllers (PLCs) and motor drives for manufacturing, "
        "chemical processing, robotics, and energy infrastructure. Unexpected electric motor bearing failures account for over "
        "40% of industrial motor breakdowns, causing catastrophic machine downtime and substantial economic losses. Traditional "
        "Condition-Based Monitoring (CBM) relies either on offline manual vibration inspections or cloud-based AI that suffers from "
        "high network bandwidth costs, latency, and operational privacy risks."
    )
    add_p(
        "This research project develops an end-to-end Edge AI anomaly detection system tailored for motor drives. "
        "The system processes high-speed vibration and multi-phase motor stator current directly on edge devices, extracting "
        "lightweight statistical and spectral features in real time without needing cloud connectivity. Offline training is conducted "
        "on a standard PC, and inference is engineered using strict pure-NumPy streaming windowing with ultra-low latency (<2 ms per 250 ms window) "
        "and minimal memory footprint (<500 KB)."
    )

    # 2. Dataset Architecture
    add_h1("2. Dataset Architecture: Paderborn University Bearing Benchmark")
    add_p(
        "The experimental validation utilizes the benchmark Paderborn University Bearing Dataset, acquired on a customized modular "
        "test bench consisting of an electric drive motor, load motor, torque measuring shaft, radial force module, and bearing housing."
    )
    add_bullet("32 Total Bearings: ", "6 Healthy baseline bearings (K001–K006), 12 Artificial Damage bearings (KA01–KA09, KI01–KI08), and 14 Real Damage bearings produced via accelerated lifetime run-to-failure fatigue testing (KA04, KA15–KA30, KB23–KB27, KI04–KI21).")
    add_bullet("2,559 Usable Recordings: ", "Each bearing was recorded across 4 distinct operating conditions with ~20 repeat runs each (80 files per bearing). Exactly one file (`N15_M01_F10_KA08_2.mat`) fails due to a corrupted internal MAT header in the source archive and is cleanly excluded via `configs/excluded_files.txt`.")
    add_bullet("4 Operating Conditions: ", "Combining speed, load torque, and radial load force: N09_M07_F10 (900 rpm, 0.7 Nm, 1000 N), N15_M01_F10 (1500 rpm, 0.1 Nm, 1000 N), N15_M07_F04 (1500 rpm, 0.7 Nm, 400 N), and N15_M07_F10 (1500 rpm, 0.7 Nm, 1000 N).")

    # Table 1: Dataset breakdown
    table1 = doc.add_table(rows=4, cols=4)
    table1.rows[0].cells[0].paragraphs[0].text = "Bearing Category"
    table1.rows[0].cells[1].paragraphs[0].text = "Number of Bearings"
    table1.rows[0].cells[2].paragraphs[0].text = "Total Recordings"
    table1.rows[0].cells[3].paragraphs[0].text = "Generation Mechanism"

    data_t1 = [
        ("Healthy (Baseline)", "6", "480", "Undamaged bearings run for run-in periods"),
        ("Artificial Damage", "12", "959", "Electric discharge machining (EDM), engraving, drilling"),
        ("Real Fatigue Damage", "14", "1,120", "Accelerated lifetime fatigue testing (pitting, spalling)"),
    ]
    for row_idx, data_row in enumerate(data_t1, start=1):
        for col_idx, text in enumerate(data_row):
            table1.rows[row_idx].cells[col_idx].paragraphs[0].text = text
    style_table(table1, [2.0, 1.3, 1.2, 2.0])

    # 3. Sensor Modalities
    add_h1("3. Sensor Modalities & Physical Sampling Rates")
    add_p(
        "Each raw MAT file contains 7 sensory channels partitioned across three distinct sampling rate tiers and physical domains:"
    )
    add_bullet("High-Rate Dynamic Channels (Nominal 64,000 Hz): ", "Includes `vibration_1` (piezoelectric accelerometer on bearing adapter, 100 mV/g) and two motor stator phase currents (`phase_current_1`, `phase_current_2` via LEM current transformers with 25 kHz 4th-order anti-aliasing Bessel filters). Each 4-second recording contains ~256,000 raw samples.")
    add_bullet("Mechanical Parameter Channels (4,000 Hz): ", "`force` (radial load cell), `speed` (speed measuring shaft TM305), and `torque` (torque transducer). Slower mechanical dynamics sampled at 4 kHz (~16,000 samples per file).")
    add_bullet("Thermal Channel (1 Hz): ", "`temp_2_bearing_module` measuring bearing housing temperature via thermocouple. Yields only 4 to 5 samples per file (slow thermal drift, not dynamically windowable).")

    add_h2("Critical Physical Discovery: Time Axis Irregularities (~11% of Files)")
    add_p(
        "During data validation, inspecting the time axis vector X[1] indicated that the mathematically calculated sampling rate "
        "fs = (N - 1) / (t_end - t_start) varied erratically between 63,999 Hz and 72,962 Hz across ~11% of recordings. "
        "To resolve whether this represented genuine physical clock jitter or a software timestamp irregularity, we conducted "
        "an empirical spectral verification on the motor current telemetry across 24 recordings at the extremes of the distribution. "
        "Because the motor is driven synchronously by an inverter, the synchronous fundamental electrical supply frequency is exact:"
    )
    add_bullet("900 rpm condition: ", "fe = (900 rpm * 4 poles) / 120 = 60.00 Hz")
    add_bullet("1500 rpm condition: ", "fe = (1500 rpm * 4 poles) / 120 = 100.00 Hz")
    add_p(
        "When computed under the nominal 64,000 Hz assumption, the spectral peak was invariant at exactly 60.00 Hz and 100.00 Hz across all 24 files "
        "(spread = 0.00 Hz). Conversely, computing spectra using the 'measured' rate produced non-physical peak frequency jitter of up to 8.5 Hz. "
        "Decision: The hardware ADC sampled data at a steady nominal 64 kHz; the MAT file timestamps contain irregular steps. "
        "All downstream feature extractors, digital filters, and edge windows strictly use the nominal 64,000 Hz."
    )

    # 4. Preprocessing & Edge Architecture
    add_h1("4. Streaming Windowing & Lightweight Feature Extraction")
    add_p(
        "To ensure zero discrepancy between offline training and future physical PLC edge deployment, the signal processing "
        "pipeline was implemented in pure NumPy without heavy machine learning or signal processing dependencies:"
    )
    add_bullet("Window Specification: ", "Window length = 0.25 s (16,000 samples at 64 kHz), non-overlapping hop = 16,000 samples. The first 15 full windows per file are extracted (shortest file duration is 3.905 s >= 3.75 s required), producing 38,385 clean windows.")
    add_bullet("StreamingWindower Class: ", "Stateful FIFO circular stream buffer that accepts arbitrary chunk sizes (from single samples up to thousands) and emits exact windows identical to offline windowing, verified mathematically in unit tests.")
    add_bullet("Feature Extraction (13 features per channel): ", "For each channel, 5 time-domain statistics (Root Mean Square, Peak-to-Peak Amplitude, Crest Factor, Skewness, Kurtosis) plus 8 log-energy FFT frequency sub-bands via np.fft.rfft.")
    add_bullet("Multimodal Feature Dimension: ", "3 high-rate channels * 13 features = 39 signal features. Mechanical context (mean force, speed, torque) is preserved in a decoupled auxiliary array (3 features).")
    add_bullet("Edge Execution Benchmark: ", "Timed on real recordings with tracemalloc OFF, extract_features achieves a mean latency of 1,601.8 µs (1.60 ms) per 250 ms window, with a peak memory allocation of 438.34 KB. This guarantees that edge microprocessors can execute inference comfortably within real-time streaming constraints.")

    # 5. Data Splitting Protocols
    add_h1("5. Leakage-Resistant Bearing-Grouped Evaluation Protocols")
    add_p(
        "A critical flaw in numerous published bearing diagnostic papers is random window-level splitting, where windows from the same "
        "recording or same bearing appear in both training and test sets. Because consecutive windows share machine vibration signatures, "
        "random splitting yields artificially inflated accuracies (>99%) that catastrophically fail in real industry. "
        "Our framework implements strict whole-bearing grouping where all recordings of a bearing reside exclusively in train, val, or test:"
    )
    add_bullet("Protocol 1 (P1 - 3-Fold Grouped Cross-Validation): ", "3 stratified folds across all 32 bearings. Each fold's test set contains 2 healthy bearings, 4 artificial damage bearings, and 4–5 real damage bearings. The remaining bearings are partitioned into train and validation sets (ensuring at least 1 healthy validation bearing per fold).")
    add_bullet("Protocol 2 (P2 - Artificial-to-Real Domain Generalization): ", "Evaluates whether models trained on cheap artificially damaged bearings can detect real-world fatigue damage. Train set = 3 healthy + 10 artificial bearings; Val set = 1 healthy + 2 artificial bearings; Test set = 2 healthy bearings + ALL 14 real run-to-failure bearings.")

    # 6. Baseline Anomaly Detection
    add_h1("6. Baseline Anomaly Detection Models & Experimental Results")
    add_p(
        "An unsupervised, healthy-only anomaly detection framework was implemented in `src/training/baseline_anomaly.py`. "
        "The scaler (StandardScaler with log10 transform on FFT bands) and models are fitted strictly on HEALTHY windows of the training bearings. "
        "The anomaly threshold is set to the 95th percentile of anomaly scores on HEALTHY validation windows (targeting a 5% False Alarm Rate). "
        "Two edge-capable models were benchmarked: Ledoit-Wolf Regularized Mahalanobis Distance and Isolation Forest (200 trees)."
    )

    # Table 2: Baseline Results
    table2 = doc.add_table(rows=7, cols=7)
    headers2 = ["Protocol", "Sensory Modality", "Model", "AUROC (All)", "AUROC (Real)", "Healthy FAR", "Real Recall"]
    for j, h_text in enumerate(headers2):
        table2.rows[0].cells[j].paragraphs[0].text = h_text

    data_t2 = [
        ("P1 (Grouped CV)", "Vibration-Only", "Mahalanobis", "0.855 ± 0.031", "0.918 ± 0.064", "0.217 ± 0.292", "0.781 ± 0.233"),
        ("P1 (Grouped CV)", "Vibration-Only", "Isolation Forest", "0.671 ± 0.036", "0.720 ± 0.074", "0.341 ± 0.409", "0.529 ± 0.392"),
        ("P1 (Grouped CV)", "Current-Only", "Mahalanobis", "0.338 ± 0.089", "0.412 ± 0.093", "0.393 ± 0.258", "0.349 ± 0.276"),
        ("P1 (Grouped CV)", "Multimodal Fusion", "Mahalanobis", "0.732 ± 0.051", "0.834 ± 0.077", "0.353 ± 0.303", "0.713 ± 0.392"),
        ("P2 (Domain Transfer)", "Vibration-Only", "Mahalanobis", "0.891", "0.891", "0.000", "0.488"),
        ("P2 (Domain Transfer)", "Current-Only", "Mahalanobis", "0.303", "0.303", "0.007", "0.002"),
    ]
    for row_idx, data_row in enumerate(data_t2, start=1):
        for col_idx, text in enumerate(data_row):
            table2.rows[row_idx].cells[col_idx].paragraphs[0].text = text
    style_table(table2, [1.1, 1.2, 1.1, 0.9, 0.9, 0.8, 0.8])

    # 7. Key Findings & Diagnostic Investigations
    add_h1("7. Critical Scientific Findings & Diagnostic Discoveries")
    add_p(
        "Our rigorous evaluation revealed three major findings that must be highlighted in the IEEE research paper:"
    )
    add_bullet("Finding 1: Vibration vs Current Diagnostic Capability: ", "Vibration signals are highly sensitive to physical impact anomalies, achieving up to 0.918 AUROC on real fatigue spalls. In contrast, stator current signals achieved poor AUROC (0.30–0.41), detecting almost no localized bearing damage. In induction motors, localized bearing raceway defects produce minute air-gap eccentricities that modulate stator currents with very low signal-to-noise ratio. Current signals alone cannot detect early bearing pitting under standard FFT sub-band energy.")
    add_bullet("Finding 2: The Healthy K002 Divergence & Bench Drift: ", "In P1 evaluation, healthy bearing K002 was flagged as anomalous on 100% of its test windows across all models and modalities. In a leave-one-healthy-out Mahalanobis evaluation (`src/training/diagnose_healthy_variability.py`), K002 had a distance of 7.17 (vs 3.15–4.97 for all other healthy bearings) and 16.67 under condition N09. Detailed examination of the raw German measuring logs revealed test bench drift: K002 was recorded 6 months earlier (March 25, 2015) by a different operator (Stefan Brocke) with a 65-minute preheating protocol at 50.5°C, whereas K001 and K003–K006 were tested in Sept–Oct 2015 by Waldemar Dück with different preheating. This proves that real industrial baseline shifts occur even among undamaged machines due to thermal and operational drift.")
    add_bullet("Finding 3: Multi-Component Damage and Prefix Inaccuracies: ", "Previously, bearing damage locations were assumed from file prefixes (KA = outer ring, KI = inner ring, KB = both). We developed `src/data/extract_damage_info.py` to parse the official damage logs. This proved that real run-to-failure testing creates multi-component spalls: bearings KI04 and KI14 have damages on BOTH the Inner Ring and Outer Ring (IR+OR), proving that prefix guesses are inaccurate for real-world fatigue defects.")

    # 8. Pending Work Roadmap
    add_h1("8. Roadmap & Pending Work to Finish the Project")
    add_p(
        "To bring the project to full completion for the IEEE journal/conference submission, the remaining engineering "
        "and scientific tasks are structured into five concrete phases:"
    )

    add_h2("Phase 1: Supervised Fault Diagnosis & Multi-Class Classification")
    add_bullet("Goal: ", "Implement `src/training/train_diagnosis.py` and `src/models/fault_diagnosis.py`.")
    add_bullet("Details: ", "Train multi-class classifiers (Random Forest, LightGBM, and 1D-CNN) to classify fault severity (Extent 1 vs 2 vs 3) and damage mode (artificial vs real spalling, pitting vs indentation).")

    add_h2("Phase 2: Advanced Feature Engineering & Invariant Normalization")
    add_bullet("Goal: ", "Implement condition-invariant scaling and advanced spectral analysis in `src/data/preprocess.py`.")
    add_bullet("Details: ", "Incorporate Motor Current Signature Analysis (MCSA) with slip-dependent sideband tracking around fundamental frequencies, Envelope Demodulation on vibration signals, and speed/torque-conditioned feature standardization to mitigate K002-style bench drift.")

    add_h2("Phase 3: Sensor Fusion Optimization")
    add_bullet("Goal: ", "Implement `src/models/fusion_model.py`.")
    add_bullet("Details: ", "Develop adaptive feature-level and decision-level fusion (e.g., gated attention or Bayesian weighting) where vibration dominates localized anomaly detection while electrical current monitors operating regime changes.")

    add_h2("Phase 4: Hardware Emulation & Industrial PLC Simulator")
    add_bullet("Goal: ", "Implement `src/plc/plc_simulator.py`.")
    add_bullet("Details: ", "Create an edge runtime runner that streams test recordings through the streaming windower over simulated Modbus TCP / OPC-UA protocols, measuring real-time inference latency and memory stability.")

    add_h2("Phase 5: Interactive Web Dashboard & IEEE Manuscript Writing")
    add_bullet("Goal: ", "Implement `src/dashboard/app.py` and write IEEE manuscript.")
    add_bullet("Details: ", "Build a Streamlit/FastAPI real-time monitoring dashboard displaying live vibration/current traces, anomaly scores, and fault diagnostics. Assemble the final paper sections: Introduction, System Architecture, Experimental Results, Diagnostic Discussion, and Edge Feasibility.")

    doc.save(OUT_PATH)
    print(f"Successfully generated: {OUT_PATH}")


if __name__ == "__main__":
    create_document()
