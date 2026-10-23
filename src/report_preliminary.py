"""Executive Summary, Table of Contents, and Reference Lists of the Project Report.

Starts directly with the technical content:
- Document Title Header
- Executive Summary / Abstract
- Table of Contents
- List of Figures
- List of Tables
- List of Abbreviations and Mathematical Symbols

(Omitted administrative placeholder pages as requested by user).
"""
from __future__ import annotations

from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from src.report_builder import ReportBuilder


def build_preliminary_pages(rb: ReportBuilder) -> None:
    # DOCUMENT TITLE BANNER (Starts directly on Page 1)
    p_title = rb.doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(4)
    r_title = p_title.add_run("EDGE AI-POWERED PLC ANOMALY DETECTION FOR MOTOR DRIVE SYSTEMS")
    r_title.bold = True
    r_title.font.name = 'Times New Roman'
    r_title.font.size = Pt(18)
    r_title.font.color.rgb = RGBColor(0x15, 0x31, 0x5B)

    p_sub = rb.doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(18)
    r_sub = p_sub.add_run("A Lightweight Multivariate Statistical Condition Monitoring Framework on the Paderborn Bearing Dataset")
    r_sub.italic = True
    r_sub.font.name = 'Times New Roman'
    r_sub.font.size = Pt(13)
    r_sub.font.color.rgb = RGBColor(0x44, 0x55, 0x66)

    # EXECUTIVE SUMMARY
    rb.add_h1("EXECUTIVE SUMMARY", page_break=False)
    rb.add_p(
        "Induction motors and variable-frequency motor drive systems represent the core electro-mechanical prime movers of modern industrial "
        "automation. Unscheduled motor shutdowns—between 40% and 51% of which originate directly from rolling-element bearing degradation—impose severe economic "
        "losses and safety hazards. While deep neural networks have achieved high benchmark accuracies in academic condition monitoring, "
        "their excessive computational complexity, high memory footprint, and reliance on closed-set supervised training render them unviable "
        "for resource-constrained industrial edge devices, such as Programmable Logic Controllers (PLCs) and low-power microcontrollers. Furthermore, "
        "real-world industrial systems rarely possess run-to-failure labeled training data covering every conceivable defect mode."
    )
    rb.add_p(
        "This project develops, validates, and benchmarks a complete, lightweight, unsupervised Edge AI anomaly detection system specifically "
        "architected for motor drive condition monitoring under stringent computational boundaries. Leveraging the benchmark Paderborn University "
        "bearing dataset (comprising 32 bearings, 2,559 usable recordings across 4 distinct speed-torque conditions, and both artificial and "
        "accelerated lifetime-tested real damage), we design a pure-NumPy edge inference engine (EdgeEngine). The pipeline extracts a "
        "13-dimensional time-frequency feature vector per 0.25-second (16,000-sample at 64 kHz) non-overlapping vibration window, comprising "
        "five statistical time-domain parameters and eight log-spaced sub-band energies via real Fast Fourier Transform (rFFT). Statistical "
        "regularization is achieved via Ledoit-Wolf covariance shrinkage on healthy baseline windows, enabling matrix pre-inversion (P = Sigma^(-1)) "
        "and runtime Mahalanobis distance scoring without online matrix inversion. Decision thresholds are strictly derived from the 95th "
        "percentile quantile of healthy validation data (setting an a priori target false-alarm rate of ~5%)."
    )
    rb.add_p(
        "Rigorous experimental evaluation across two rigorous protocols demonstrates the strengths and boundaries of the architecture: "
        "Under 3-fold grouped cross-validation (Protocol 1), the vibration-only Mahalanobis detector achieves a mean AUROC of 0.8550 ± 0.0379 "
        "(real-damage recall 78.11 ± 28.48%). Under the challenging artificial-to-real generalization protocol (Protocol 2, where all 14 real "
        "damage bearings appear exclusively in the test partition), the system achieves an AUROC of 0.8912 with an empirical test false-alarm "
        "rate of 0.04% on healthy test bearings (K005/K006) and detects 7 out of 14 real-damage bearings at the standard >= 50% window threshold. "
        "Empirical investigation reveals that phase-current sub-band features (AUROC 0.3031) and early concatenation fusion (AUROC 0.7734) underperform "
        "vibration alone, establishing that adding uninformative electrical sub-bands dilutes the metric space under shrinkage. An exhaustive "
        "spectral line check across all 2,559 recordings confirms that the dominant phase-current line matches 4 × shaft frequency in 100.0% "
        "of files within 1 Hz, verifying data physical validity."
    )
    rb.add_p(
        "For edge deployment, an industrial Modbus TCP PLC simulator was implemented with a 100 ms scan loop, hosting holding registers (HR0–HR5) "
        "and discrete coils (Coil 0: Alarm, Coil 1: Maintenance Request latched after >= 2.0 s of continuous stream-time alarm). In resource-constrained "
        "Docker emulation (--cpus=1, memory=512m/1g), the engine achieves a mean window inference latency of 0.92 ms, a peak memory footprint of "
        "22.2 MB (including Python runtime), and a real-time factor of 0.00395 (~253x faster than real-time), guaranteeing that real-time deadlines "
        "hold even under hypothetical 20x hardware clock slowdowns. All code, model weights (1.65 KB parameters; 4.31 KB artifact), and 52 unit/integration "
        "tests pass without regressions, establishing an honest, verifiable foundation for industrial edge condition monitoring."
    )

    # TABLE OF CONTENTS
    rb.add_h1("TABLE OF CONTENTS")
    toc_items = [
        ("EXECUTIVE SUMMARY", "1"),
        ("LIST OF FIGURES", "3"),
        ("LIST OF TABLES", "4"),
        ("LIST OF ABBREVIATIONS AND SYMBOLS", "5"),
        ("CHAPTER 1: INTRODUCTION", "7"),
        ("  1.1 Application Domain and Industrial Context", "7"),
        ("  1.2 Background and Motivation", "8"),
        ("  1.3 The Real-World Engineering Problem", "9"),
        ("  1.4 Importance of Unsupervised Anomaly Detection", "10"),
        ("  1.5 Limitations of Conventional Approaches", "11"),
        ("  1.6 Motivation for Selected Mathematical Methods", "12"),
        ("  1.7 High-Level System Overview", "13"),
        ("  1.8 Project Objectives", "14"),
        ("  1.9 Specific Technical Goals", "14"),
        ("  1.10 Scope and Operational Boundaries", "15"),
        ("  1.11 Intended End-Users and Applications", "16"),
        ("  1.12 Summary of Contributions", "17"),
        ("  1.13 Report Organization", "18"),
        ("CHAPTER 2: PROBLEM STATEMENT AND REQUIREMENTS", "19"),
        ("  2.1 Detailed Problem Statement", "19"),
        ("  2.2 Existing Problem-Solving Approaches", "20"),
        ("  2.3 Limitations and Challenges in the Application Domain", "21"),
        ("  2.4 Proposed Statistical Anomaly Framework", "22"),
        ("  2.5 Functional Requirements (FR)", "23"),
        ("  2.6 Non-Functional Requirements (NFR)", "24"),
        ("  2.7 Hardware Constraints and Target Platforms", "25"),
        ("  2.8 Software Environment and Toolchain", "26"),
        ("  2.9 Computational and Memory Budgets", "27"),
        ("  2.10 Performance Criteria and Success Metrics", "28"),
        ("  2.11 Operational Assumptions and Constraints", "29"),
        ("  2.12 Project Boundaries and Emulation Disclaimers", "30"),
        ("CHAPTER 3: LITERATURE REVIEW AND TECHNICAL BACKGROUND", "31"),
        ("  3.1 Mechanics of Rolling-Element Bearing Degradation", "31"),
        ("  3.2 Bearing Characteristic Defect Frequencies", "32"),
        ("  3.3 Motor Current Signature Analysis (MCSA)", "33"),
        ("  3.4 Unsupervised Anomaly Detection Paradigms", "34"),
        ("  3.5 Covariance Estimation in High Dimensions", "35"),
        ("  3.6 Industrial Edge AI Computing Standards", "36"),
        ("  3.7 The Paderborn University Bearing Dataset", "37"),
        ("  3.8 Research Gap and Project Positioning", "38"),
        ("CHAPTER 4: SYSTEM ARCHITECTURE AND OVERALL DESIGN", "39"),
        ("  4.1 System Overview and Architecture", "39"),
        ("  4.2 Hardware/Software Boundary and Interfaces", "40"),
        ("  4.3 Edge Inference Subsystem", "41"),
        ("  4.4 PLC Simulator and Industrial Bus Interface", "42"),
        ("  4.5 End-to-End Operational Data Flow", "43"),
        ("  4.6 Software Modularity and Class Organization", "44"),
        ("  4.7 Execution Pipelines", "45"),
        ("CHAPTER 5: DATASET DESCRIPTION AND DATA MANAGEMENT", "46"),
        ("  5.1 Paderborn University Experimental Test Rig", "46"),
        ("  5.2 Bearing Inventory and Damage Typology", "47"),
        ("  5.3 Operating Conditions Matrix", "48"),
        ("  5.4 Sensor Instrumentation and Channel Formats", "49"),
        ("  5.5 Sampling Frequency and Line-Frequency Validation", "50"),
        ("  5.6 File Formats, Raw Extraction, and Storage", "51"),
        ("  5.7 Experimental Data Partitions: Protocol 1 and Protocol 2", "52"),
        ("  5.8 Data Quality Audit and Missing Values", "53"),
        ("CHAPTER 6: DATA PREPROCESSING AND FEATURE ENGINEERING", "54"),
        ("  6.1 Preprocessing Pipeline Overview", "54"),
        ("  6.2 Streaming Circular Sliding Windowing", "55"),
        ("  6.3 Window Size Justification and Physical Scale", "56"),
        ("  6.4 Time-Domain Statistical Parameter Extraction", "57"),
        ("  6.5 Discrete Fourier Transform and Sub-Band Energy", "58"),
        ("  6.6 Logarithmic Frequency Edge Formulation", "59"),
        ("  6.7 Log-Energy Dynamic Range Transformation", "60"),
        ("  6.8 Offline Healthy Z-Score Standardization", "61"),
        ("CHAPTER 7: METHODOLOGY AND ALGORITHM DESIGN", "62"),
        ("  7.1 Overall Methodological Framework", "62"),
        ("  7.2 Design Rationale and Theoretical Justification", "63"),
        ("  7.3 Mathematical Formulation of One-Class Anomaly Detection", "64"),
        ("  7.4 Input Signal Representation", "65"),
        ("  7.5 Feature Space Representation", "66"),
        ("  7.6 Preprocessing and Feature Normalization", "67"),
        ("  7.7 Algorithmic Workflow and Pseudocode", "68"),
        ("  7.8 Training Methodology", "69"),
        ("  7.9 Inference Methodology: Zero-Inversion Runtime", "70"),
        ("  7.10 Decision-Making Procedure and Debounced State Machine", "71"),
        ("  7.11 Health Percentage Indicator Mapping", "72"),
        ("  7.12 Confidence Estimation and Quantile Calibration", "73"),
        ("  7.13 Integration Between System Components", "74"),
        ("  7.14 Computational Complexity Analysis", "75"),
        ("CHAPTER 8: MACHINE LEARNING MODEL IMPLEMENTATION", "76"),
        ("  8.1 Purpose and Architectural Role", "76"),
        ("  8.2 Model Selection Rationale: Ledoit-Wolf Covariance vs Alternative Architectures", "77"),
        ("  8.3 Ledoit-Wolf Covariance Shrinkage Derivation", "78"),
        ("  8.4 Exported Model Artifact Specification", "79"),
        ("  8.5 Pure NumPy Execution Engine Implementation", "80"),
        ("CHAPTER 9: MULTIMODAL LEARNING AND FUSION", "81"),
        ("  9.1 Motivation for Multimodal Sensor Exploration", "81"),
        ("  9.2 Feature Extraction Across Current Modality", "82"),
        ("  9.3 Multimodal Fusion Strategy: Early Feature Concatenation", "83"),
        ("  9.4 Empirical Comparative Evaluation: Vibration vs Current vs Fusion", "84"),
        ("  9.5 Physical and Technical Analysis: Why Motor Current Degrades Performance", "85"),
        ("  9.6 Architectural Decision: Deployment of Vibration-Only Pipeline", "86"),
        ("CHAPTER 10: MODEL TRAINING AND EXPERIMENTAL CONFIGURATION", "87"),
        ("  10.1 Training Environment and Frameworks", "87"),
        ("  10.2 Experimental Validation Protocols: P1 vs P2", "88"),
        ("  10.3 Training Configuration and Hyperparameter Table", "89"),
        ("CHAPTER 11: SYSTEM IMPLEMENTATION AND CODE EXPLANATION", "90"),
        ("  11.1 Repository Architecture and Module Organization", "90"),
        ("  11.2 Core Source Module Descriptions", "91"),
        ("  11.3 Automated Verification and Pytest Test Suite", "92"),
        ("CHAPTER 12: EDGE AI, RESOURCE CONSTRAINTS, AND DEPLOYMENT", "93"),
        ("  12.1 Edge AI Computing Paradigm in Industrial Automation", "93"),
        ("  12.2 Target Embedded Hardware Specifications", "94"),
        ("  12.3 Containerized Resource Emulation Architecture", "95"),
        ("  12.4 Measured Execution Latency and Throughput Benchmarks", "96"),
        ("  12.5 Hypothetical Edge Core Slowdown Projections", "97"),
        ("  12.6 Industrial Modbus TCP Register Mapping", "98"),
        ("CHAPTER 13: EXPERIMENTAL EVALUATION AND PERFORMANCE METRICS", "99"),
        ("  13.1 Experimental Objectives and Evaluation Criteria", "99"),
        ("  13.2 Evaluation Metrics Formulation", "100"),
        ("  13.3 Statistical Significance: Non-Parametric Bootstrap Confidence Intervals", "101"),
        ("CHAPTER 14: RESULTS, GRAPHS, AND TECHNICAL ANALYSIS", "102"),
        ("  14.1 Comprehensive Experimental Results Summary", "102"),
        ("  14.2 Graphical Analysis: Edge Streaming Timelines", "103"),
        ("  14.3 Graphical Analysis: Per-Bearing Anomaly Detection Rates", "104"),
        ("  14.4 In-Depth Analysis of Detection Rates Across Damage Categories", "105"),
        ("  14.5 Bootstrap Stratified Confidence Intervals", "106"),
        ("  14.6 Healthy Machine-to-Machine Variability Analysis: The K002 Sensitivity Finding", "107"),
        ("  14.7 Electrical-Line Consistency Verification Across All 2,559 Recordings", "108"),
        ("CHAPTER 15: SYSTEM WORKFLOW AND PRACTICAL OPERATION", "109"),
        ("  15.1 Operator Workflow and Step-by-Step Execution Guide", "109"),
        ("CHAPTER 16: DISCUSSION AND INTERPRETATION", "110"),
        ("  16.1 Achievement of Project Objectives", "110"),
        ("  16.2 Technical Strengths of the Implemented Approach", "111"),
        ("  16.3 Engineering Trade-Offs", "112"),
        ("CHAPTER 17: LIMITATIONS AND FUTURE ENHANCEMENTS", "113"),
        ("  17.1 Current System Limitations", "113"),
        ("  17.2 Targeted Future Enhancements", "114"),
        ("CHAPTER 18: CONCLUSION", "115"),
        ("  18.1 Executive Summary of Technical Achievements", "115"),
        ("REFERENCES", "117"),
        ("APPENDICES", "120"),
        ("  APPENDIX A: Complete Project Directory Structure", "120"),
        ("  APPENDIX B: Mathematical Derivations: Ledoit-Wolf Shrinkage & Precision Formulation", "122"),
        ("  APPENDIX C: Complete 32-Bearing Dataset Inventory", "124"),
        ("  APPENDIX D: Industrial Modbus TCP Register & Coil Specification", "126"),
        ("  APPENDIX E: Automated Pytest Unit and Integration Test Catalog", "128"),
        ("  APPENDIX F: Technical Glossary of Industrial Automation and Machine Learning Terms", "130"),
    ]
    rb.add_table(["Chapter / Section Heading", "Page"], toc_items, [Inches(5.47), Inches(0.8)])

    # LIST OF FIGURES
    rb.add_h1("LIST OF FIGURES")
    fig_items = [
        ("Figure 4.1", "Architectural block diagram of the Edge AI anomaly detection system", "40"),
        ("Figure 4.2", "End-to-end data processing and streaming inference workflow", "43"),
        ("Figure 11.1", "Repository directory hierarchy and modular separation of concerns", "90"),
        ("Figure 14.1", "Live streaming anomaly score timelines across healthy (K001), artificial EDM damage (KA01), and real fatigue spalling (KA04)", "103"),
        ("Figure 14.2", "Empirical per-bearing anomaly detection rates (% of windows flagged above threshold) on the Protocol 2 benchmark", "104"),
    ]
    rb.add_table(["Figure Number", "Figure Caption / Title", "Page"], fig_items, [Inches(1.5), Inches(4.0), Inches(0.77)])

    # LIST OF TABLES
    rb.add_h1("LIST OF TABLES")
    tbl_items = [
        ("Table 2.1", "Functional and Non-Functional Engineering Requirements Matrix", "24"),
        ("Table 5.1", "Paderborn Bearing Dataset Operating Conditions Matrix", "48"),
        ("Table 5.2", "Summary of the 32 Bearings Evaluated in the Project", "49"),
        ("Table 6.1", "Complete 13-Feature Vibration Vector Specification", "61"),
        ("Table 8.1", "Exported Model Artifact Array Breakdown and Memory Footprint", "79"),
        ("Table 9.1", "Multimodal Comparative Performance: Vibration vs Motor Current vs Fusion", "84"),
        ("Table 10.1", "Deployed Model Hyperparameters and Operational Settings", "89"),
        ("Table 11.1", "Automated Pytest Suite Coverage and Verification Matrix", "92"),
        ("Table 12.1", "Computational Latency and Throughput Benchmarks (Desktop vs Docker)", "96"),
        ("Table 12.2", "Hypothetical Edge Core Slowdown Projections and Real-Time Headroom", "97"),
        ("Table 12.3", "Modbus TCP Holding Register and Coil Memory Map", "98"),
        ("Table 14.1", "Comprehensive Experimental Evaluation Across Protocols, Models, and Modalities", "102"),
        ("Table 14.2", "Detailed Per-Bearing Diagnostic Performance on Protocol 2 Held-Out Benchmark", "105"),
        ("Table 14.3", "Bootstrap Stratified 95% Confidence Intervals for Evaluation Metrics", "106"),
        ("Table C.1", "Comprehensive 32-Bearing Dataset Inventory and Damage Characteristics", "124"),
        ("Table D.1", "Industrial Modbus Register & Coil Functional Specifications", "126"),
        ("Table E.1", "Automated Pytest Unit and Integration Test Catalog", "128"),
        ("Table F.1", "Technical Glossary of Industrial Automation and Machine Learning Terms", "130"),
    ]
    rb.add_table(["Table Number", "Table Title / Description", "Page"], tbl_items, [Inches(1.4), Inches(4.1), Inches(0.77)])

    # LIST OF ABBREVIATIONS AND SYMBOLS
    rb.add_h1("LIST OF ABBREVIATIONS AND SYMBOLS")
    abbrevs = [
        ("ADC", "Analog-to-Digital Converter"),
        ("AI", "Artificial Intelligence"),
        ("ALARM", "Operational state indicating sustained severe anomaly"),
        ("API", "Application Programming Interface"),
        ("ARM", "Advanced RISC Machines (Microprocessor Architecture)"),
        ("AUROC", "Area Under the Receiver Operating Characteristic"),
        ("BEMF", "Back Electromotive Force"),
        ("BPFI", "Ball Pass Frequency of Inner Ring"),
        ("BPFO", "Ball Pass Frequency of Outer Ring"),
        ("BSF", "Ball Spin Frequency"),
        ("CFS", "Completely Fair Scheduler (Linux Kernel)"),
        ("CMSIS", "Cortex Microcontroller Software Interface Standard"),
        ("CPU", "Central Processing Unit"),
        ("CV", "Cross-Validation"),
        ("DAQ", "Data Acquisition System"),
        ("DFT", "Discrete Fourier Transform"),
        ("DMA", "Direct Memory Access"),
        ("DSP", "Digital Signal Processing / Digital Signal Processor"),
        ("FAR", "False Alarm Rate (False Positive Rate on Healthy Windows)"),
        ("FFT", "Fast Fourier Transform"),
        ("FIFO", "First-In, First-Out (Buffer structure)"),
        ("FLOP", "Floating-Point Operation"),
        ("FPU", "Floating-Point Unit"),
        ("FTF", "Fundamental Train Frequency (Cage Frequency)"),
        ("HR", "Holding Register (Modbus standard 16-bit register)"),
        ("I/O", "Input / Output"),
        ("IEEE", "Institute of Electrical and Electronics Engineers"),
        ("IoT", "Internet of Things"),
        ("LW", "Ledoit-Wolf (Covariance Shrinkage Estimator)"),
        ("MAT", "MATLAB Binary Data File Format"),
        ("MCSA", "Motor Current Signature Analysis"),
        ("MCU", "Microcontroller Unit"),
        ("Modbus", "Industrial Communication Protocol for Electronic Controllers"),
        ("NFR", "Non-Functional Requirement"),
        ("NPZ", "NumPy Zipped Archive File Format"),
        ("OOM", "Out Of Memory"),
        ("PLC", "Programmable Logic Controller"),
        ("RAM", "Random Access Memory"),
        ("rFFT", "Real-input Fast Fourier Transform"),
        ("RMS", "Root Mean Square"),
        ("ROC", "Receiver Operating Characteristic"),
        ("RTF", "Real-Time Factor (Execution Time / Audio Stream Time)"),
        ("SBC", "Single Board Computer"),
        ("TCP/IP", "Transmission Control Protocol / Internet Protocol"),
        ("WSL2", "Windows Subsystem for Linux 2"),
    ]
    rb.add_table(["Abbreviation", "Full Technical Description"], abbrevs, [Inches(1.8), Inches(4.47)])

    symbols = [
        ("fs", "Sampling frequency (nominal 64,000 Hz for high-rate vibration and current)"),
        ("N", "Window length in discrete samples (16,000 samples = 0.25 s at 64 kHz)"),
        ("H", "Hop size in samples between successive evaluation windows (16,000 samples = 0.25 s)"),
        ("x[n]", "Discrete-time raw vibration signal array at sample index n"),
        ("X[k]", "One-sided Discrete Fourier Transform complex coefficient at frequency bin k"),
        ("mu (μ)", "Empirical mean vector computed from standard-scaled healthy training windows"),
        ("Sigma (Σ)", "Empirical sample covariance matrix (13 × 13)"),
        ("Sigma_LW (Σ_LW)", "Well-conditioned Ledoit-Wolf regularized covariance shrinkage matrix"),
        ("rho (ρ)", "Optimal Ledoit-Wolf shrinkage intensity parameter (0 <= ρ <= 1)"),
        ("P", "Precomputed precision matrix, defined as the inverse covariance matrix P = Sigma_LW^(-1)"),
        ("z", "Normalized feature vector transformed by offline healthy standardization"),
        ("D_M(z)", "Mahalanobis anomaly score (statistical distance from the healthy baseline centroid)"),
        ("tau (τ)", "Anomaly decision threshold, calibrated at the 95th percentile quantile of healthy validation scores"),
        ("alpha (α)", "Target false-alarm probability (nominal α = 0.05 or 5.0%)"),
    ]
    rb.add_table(["Mathematical Symbol", "Definition and Project Significance"], symbols, [Inches(1.8), Inches(4.47)])
    print("Checkpoint: Executive summary, TOC, and preliminary reference tables successfully built.")


if __name__ == "__main__":
    rb = ReportBuilder()
    build_preliminary_pages(rb)
    rb.save(rb.doc)
