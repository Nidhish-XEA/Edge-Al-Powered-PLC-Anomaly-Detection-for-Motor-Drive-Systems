"""
Master script to assemble the complete formal B.Tech Project Report
for Presidency University, Bengaluru (Presidency School of Computer Science and Engineering).
"""

import os
import sys
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_SECTION_START
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

from generate_final_report import (
    set_cell_background,
    set_cell_margins,
    set_table_borders,
    add_placeholder_run,
    add_body_p,
    add_chap_heading,
    add_sec_heading,
    add_subsec_heading,
    add_figure,
    add_table_custom,
    add_equation_block
)
from report_content_part_bc import populate_report_body

def main():
    print("Beginning Project Report generation...")
    os.makedirs("report_output", exist_ok=True)
    
    base_docx_path = "report_reference/PART-A_SAME_PROGRAM_Dr.Gopal.docx"
    output_docx_path = "report_output/Project_Report.docx"
    
    doc = docx.Document(base_docx_path)
    print(f"Loaded base template: {base_docx_path} ({len(doc.paragraphs)} paragraphs)")

    # -------------------------------------------------------------------------
    # PART A: UPDATE PLACEHOLDERS AND TITLES
    # -------------------------------------------------------------------------
    project_title = "EDGE AI-POWERED PLC ANOMALY DETECTION FOR INDUSTRIAL MOTOR DRIVE SYSTEMS"
    
    # 1. Title on Cover Page (Paragraph 1)
    p1 = doc.paragraphs[1]
    p1.text = ""
    r1 = p1.add_run(f'“{project_title}”')
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(18)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(0, 0, 0)
    p1.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Student Names on Cover Page (Paragraphs 5, 6, 7)
    for idx, p_idx in enumerate([5, 6, 7]):
        p = doc.paragraphs[p_idx]
        p.text = ""
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_placeholder_run(p, f"[STUDENT {idx+1} NAME – USN]")

    # Guide Name on Cover Page (Paragraph 10)
    p10 = doc.paragraphs[10]
    p10.text = ""
    p10.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_placeholder_run(p10, "[GUIDE NAME – DESIGNATION, PSCS]")

    # Degree Program on Cover Page (Paragraphs 14, 15)
    doc.paragraphs[14].text = "COMPUTER ENGINEERING"
    doc.paragraphs[14].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[15].text = ""

    # Bonafide Certificate Body (Paragraph 28)
    p28 = doc.paragraphs[28]
    p28.text = "Certified that this report "
    r = p28.add_run(f'“{project_title}”')
    r.font.name = "Times New Roman"
    r.font.bold = True
    p28.add_run(" is a bonafide work of ")
    add_placeholder_run(p28, "[STUDENT 1 NAME – USN]")
    p28.add_run(", ")
    add_placeholder_run(p28, "[STUDENT 2 NAME – USN]")
    p28.add_run(", and ")
    add_placeholder_run(p28, "[STUDENT 3 NAME – USN]")
    p28.add_run(", who have successfully carried out the project work and submitted the report for partial fulfilment of the requirements for the award of the degree of ")
    r_deg = p28.add_run("BACHELOR OF TECHNOLOGY in COMPUTER ENGINEERING")
    r_deg.font.name = "Times New Roman"
    r_deg.font.bold = True
    p28.add_run(" during the academic year 2026-27.")
    p28.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p28.paragraph_format.line_spacing = 1.5

    # Bonafide Signatures Table (Table 0)
    t0 = doc.tables[0]
    t0.rows[0].cells[0].paragraphs[0].text = ""
    add_placeholder_run(t0.rows[0].cells[0].paragraphs[0], "[GUIDE NAME – DESIGNATION, PSCS]")
    t0.rows[0].cells[0].paragraphs[0].add_run("\nProject Guide, PSCS\nPresidency University")
    for r in t0.rows[0].cells[0].paragraphs[0].runs:
        r.font.name = "Times New Roman"

    # Viva-Voce Body (Paragraph 54)
    p54 = doc.paragraphs[54]
    p54.text = "This is to certify that "
    add_placeholder_run(p54, "[STUDENT 1 NAME – USN]")
    p54.add_run(", ")
    add_placeholder_run(p54, "[STUDENT 2 NAME – USN]")
    p54.add_run(", and ")
    add_placeholder_run(p54, "[STUDENT 3 NAME – USN]")
    p54.add_run(" have been subjected to the Viva-voce Examination on 28-11-2026 at Presidency University, Bengaluru.")
    p54.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p54.paragraph_format.line_spacing = 1.5

    # Declaration Body (Paragraph 62)
    p62 = doc.paragraphs[62]
    p62.text = "We the students of final year B.Tech in COMPUTER ENGINEERING, at Presidency University, Bengaluru, named "
    add_placeholder_run(p62, "[STUDENT 1 NAME – USN]")
    p62.add_run(", ")
    add_placeholder_run(p62, "[STUDENT 2 NAME – USN]")
    p62.add_run(", and ")
    add_placeholder_run(p62, "[STUDENT 3 NAME – USN]")
    p62.add_run(", hereby declare that the project work titled ")
    r_decl = p62.add_run(f'“{project_title}”')
    r_decl.font.name = "Times New Roman"
    r_decl.font.bold = True
    p62.add_run(" has been independently carried out by us and submitted in partial fulfillment for the award of the degree of B.Tech in COMPUTER ENGINEERING during the academic year of 2026-27. Further, the matter embodied in the project has not been submitted previously by anybody for the award of any Degree or Diploma to any other institution.")
    p62.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p62.paragraph_format.line_spacing = 1.5

    # Declaration Signatures (Paragraphs 64, 65, 66)
    for idx, p_idx in enumerate([64, 65, 66]):
        p = doc.paragraphs[p_idx]
        p.text = ""
        add_placeholder_run(p, f"[STUDENT {idx+1} NAME – USN]")
        p.add_run(f"\t\t\tStudent {idx+1} Signature")

    # Declaration Date (Paragraph 69)
    doc.paragraphs[69].text = "DATE: 28-11-2026"

    # Acknowledgement Guide (Paragraph 75)
    p75 = doc.paragraphs[75]
    p75.text = "We would like to sincerely thank our internal guide "
    add_placeholder_run(p75, "[GUIDE NAME – DESIGNATION, PSCS]")
    p75.add_run(", Presidency School of Computer Science and Engineering, Presidency University, for his/her moral support, motivation, timely guidance and encouragement provided to us during the period of our project work.")
    p75.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p75.paragraph_format.line_spacing = 1.5

    # Acknowledgement Students (Paragraphs 78, 79, 80)
    for idx, p_idx in enumerate([78, 79, 80]):
        p = doc.paragraphs[p_idx]
        p.text = ""
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        add_placeholder_run(p, f"[STUDENT {idx+1} NAME – USN]")

    print("Part A updated with project metadata and highlighted placeholders.")

    # -------------------------------------------------------------------------
    # PART B: PRELIMINARIES (ROMAN PAGE NUMBERING)
    # -------------------------------------------------------------------------
    sec_b = doc.add_section(WD_SECTION_START.NEW_PAGE)
    sec_b.top_margin = Inches(1.0)
    sec_b.bottom_margin = Inches(1.0)
    sec_b.left_margin = Inches(1.0)
    sec_b.right_margin = Inches(1.0)
    
    # Configure Roman page numbering starting at v (5)
    sectPr_b = sec_b._sectPr
    pgNumType_b = parse_xml(r'<w:pgNumType %s w:fmt="roman" w:start="5"/>' % nsdecls('w'))
    sectPr_b.append(pgNumType_b)
    
    # Unlink header and footer from Part A
    sec_b.header.is_linked_to_previous = False
    sec_b.footer.is_linked_to_previous = False
    
    # Preliminary footer: centered roman page number
    p_ftr_b = sec_b.footer.paragraphs[0]
    p_ftr_b.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_ftr_b = p_ftr_b.add_run()
    fldSimple_b = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls('w'))
    p_ftr_b._p.append(fldSimple_b)
    r_ftr_b.font.name = "Times New Roman"
    r_ftr_b.font.size = Pt(10)

    # 1. ABSTRACT
    p_abs_title = doc.add_paragraph()
    p_abs_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abs_title.paragraph_format.space_before = Pt(18)
    p_abs_title.paragraph_format.space_after = Pt(18)
    r_abs = p_abs_title.add_run("ABSTRACT")
    r_abs.font.name = "Times New Roman"
    r_abs.font.size = Pt(16)
    r_abs.font.bold = True

    add_body_p(doc, 
        "Electric induction motors are fundamental electromechanical drivers across modern manufacturing, power generation, and process "
        "industries. Rolling element bearing degradation constitutes between 41% and 45% of all induction motor failures, frequently triggering "
        "catastrophic downtime, secondary mechanical destruction, and exorbitant emergency repair costs. Conventional Condition-Based Maintenance "
        "(CBM) frameworks increasingly rely on centralized cloud-based machine learning pipelines. However, continuous transmission of multi-channel "
        "high-frequency sensor telemetry to remote cloud servers suffers from excessive bandwidth expenses, non-deterministic transmission latency, "
        "and severe cybersecurity vulnerabilities in air-gapped industrial facilities. Furthermore, state-of-the-art academic machine learning "
        "models frequently suffer from methodological flaws, notably grouped data leakage across continuous time-series slices and poor out-of-distribution "
        "generalization when transitioning from artificially seeded defects to real, natural run-to-failure fatigue degradation.")

    add_body_p(doc, 
        "This project presents the design, mathematical formulation, and embedded deployment of an Edge AI-Powered Industrial Motor Anomaly "
        "Detection System physically integrated with industrial Programmable Logic Controllers (PLCs). Operating on continuous 64 kHz mechanical "
        "vibration streams, the system deploys an optimized, pure C-compatible runtime (`EdgeEngine`) that segments continuous data into 16,000-sample "
        "(0.25 s) non-overlapping windows. The engine extracts ten vectorized statistical time- and spectral-domain features, evaluating an unsupervised "
        "anomaly metric via the Ledoit-Wolf optimal covariance shrinkage estimator and regularized Mahalanobis distance. By shrinking the empirical "
        "sample covariance matrix toward a well-conditioned spherical target, the system guarantees numerical invertibility and statistical "
        "robustness without requiring labeled fault data or empirical hyperparameter tuning. A calibrated empirical threshold (Q95 = 18.95) derived "
        "from independent healthy validation data establishes an automated decision boundary.")

    add_body_p(doc, 
        "Rigorous empirical evaluation was conducted on the comprehensive Paderborn University bearing dataset under a strict zero-leakage grouped "
        "partitioning protocol (P1 cross-validation and P2 holdout). On the P2 holdout benchmark comprising 16 unseen bearings, the model achieved "
        "an Area Under the ROC Curve (AUROC) of 0.8912 across 14 natural accelerated fatigue bearings while achieving flawless 0.0% false alarm "
        "rejection on healthy holdout bearings. Conversely, Motor Current Signature Analysis (MCSA) achieved an AUROC of only 0.3150, confirming "
        "that motor current is heavily masked by load torque dynamics and justifying our architecture's strict modality isolation. On edge hardware, "
        "the inference engine executes in an average of 1.13 ms per window, consuming less than 0.5% of the 250 ms real-time deadline with a working "
        "memory footprint under 500 KB RAM. An integrated industrial Modbus TCP server exposes holding registers HR0-HR8 and discrete alarm coils, "
        "governed by a 3-window debounce finite state machine that provides automated, chattering-free circuit breaker trip protection.")

    # 2. TABLE OF CONTENTS
    doc.add_page_break()
    p_toc_title = doc.add_paragraph()
    p_toc_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_toc_title.paragraph_format.space_before = Pt(18)
    p_toc_title.paragraph_format.space_after = Pt(18)
    r_toc = p_toc_title.add_run("TABLE OF CONTENTS")
    r_toc.font.name = "Times New Roman"
    r_toc.font.size = Pt(16)
    r_toc.font.bold = True

    toc_data = [
        ["", "ABSTRACT", "v"],
        ["", "LIST OF FIGURES", "vii"],
        ["", "LIST OF TABLES", "viii"],
        ["", "ABBREVIATIONS", "ix"],
        ["CHAPTER 1", "INTRODUCTION", "1"],
        ["", "1.1 Background of Industrial Condition Monitoring and Predictive Maintenance", "1"],
        ["", "1.2 Physics of Induction Motors and Rolling Element Bearing Failures", "2"],
        ["", "1.3 The Paradigm Shift: Cloud vs. Edge Computing in Industrial IoT", "3"],
        ["", "1.4 Edge Computing Constraints and Hardware Feasibility", "4"],
        ["", "1.5 Problem Statement", "5"],
        ["", "1.6 Scope and Boundaries of the Project", "5"],
        ["", "1.7 Report Organization", "6"],
        ["CHAPTER 2", "LITERATURE SURVEY", "8"],
        ["", "2.1 Vibration Spectral Analysis and Classic Signal Processing Techniques", "8"],
        ["", "2.2 Motor Current Signature Analysis (MCSA) and Electrical Monitoring", "9"],
        ["", "2.3 Machine Learning and Deep Learning Methodologies", "9"],
        ["", "2.4 Covariance Estimation and Mahalanobis Metric Learning", "10"],
        ["", "2.5 Industrial Protocols and Embedded Edge Automation", "11"],
        ["", "2.6 Comprehensive Literature Summary and Comparative Evaluation", "11"],
        ["CHAPTER 3", "RESEARCH GAPS OF EXISTING METHODS", "13"],
        ["", "3.1 Grouped Data Leakage in Condition Monitoring Benchmarks", "13"],
        ["", "3.2 The Artificial Damage vs. Real Fatigue Damage Discrepancy", "13"],
        ["", "3.3 The False Promise of Motor Current for Nascent Mechanical Faults", "14"],
        ["", "3.4 Deterministic Latency and Computational Budget Barriers", "14"],
        ["", "3.5 Lack of Industrial Fieldbus and PLC Protocol Integration", "15"],
        ["", "3.6 Research Gap-to-Solution Mapping Matrix", "15"],
        ["CHAPTER 4", "PROPOSED METHODOLOGY", "17"],
        ["", "4.1 System Overview and End-to-End Edge Architecture", "17"],
        ["", "4.2 Multi-Modal Sensor Ingestion and Window Harmonization", "17"],
        ["", "4.3 Mathematical Formulation of 10-Dimensional Edge Feature Set", "18"],
        ["", "4.4 Ledoit-Wolf Optimal Shrinkage Covariance Estimation", "19"],
        ["", "4.5 Regularized Mahalanobis Anomaly Distance Metric", "20"],
        ["", "4.6 Statistical Baseline Calibration and Threshold Determination", "20"],
        ["CHAPTER 5", "OBJECTIVES", "22"],
        ["", "5.1 Primary Project Objective", "22"],
        ["", "5.2 Specific Technical Sub-Objectives", "22"],
        ["", "5.3 Measurable Success Criteria and Key Performance Indicators", "23"],
        ["CHAPTER 6", "SYSTEM DESIGN & IMPLEMENTATION", "25"],
        ["", "6.1 Hardware and Embedded Target Architecture", "25"],
        ["", "6.2 EdgeEngine C-Compatible Pure-NumPy Architecture", "25"],
        ["", "6.3 Industrial Tri-State Alarm State Machine with Temporal Debouncing", "26"],
        ["", "6.4 Industrial Modbus TCP PLC Register Map and Telemetry", "27"],
        ["", "6.5 Edge Deployment Containerization and Microservices", "28"],
        ["", "6.6 Operator Diagnostic Dashboard Architecture", "29"],
        ["CHAPTER 7", "TIMELINE FOR EXECUTION OF PROJECT (GANTT CHART)", "30"],
        ["", "7.1 Work Breakdown Structure (WBS) and Project Phases", "30"],
        ["", "7.2 Project Execution Gantt Chart", "31"],
        ["", "7.3 Risk Management and Technical Mitigation Strategies", "31"],
        ["CHAPTER 8", "OUTCOMES", "33"],
        ["", "8.1 Tangible Technical Deliverables", "33"],
        ["", "8.2 Algorithmic and Scientific Contributions", "33"],
        ["", "8.3 Industrial and Economic Impact", "34"],
        ["", "8.4 Objective-to-Outcome Traceability Matrix", "34"],
        ["CHAPTER 9", "RESULTS AND DISCUSSIONS", "36"],
        ["", "9.1 Experimental Test Environment and Benchmark Specifications", "36"],
        ["", "9.2 Empirical P2 Holdout Evaluation Results on Real Fatigue Bearings", "36"],
        ["", "9.3 Comparative AUROC Evaluation Across Sensor Modalities", "39"],
        ["", "9.4 Edge Execution Benchmarks and Latency Profiling", "40"],
        ["", "9.5 Regression and System Verification Test Suite", "42"],
        ["", "CONCLUSION AND FUTURE WORK", "43"],
        ["", "REFERENCES", "45"],
        ["APPENDIX A", "PSEUDOCODE", "47"],
        ["APPENDIX B", "SCREENSHOTS", "49"],
        ["APPENDIX C", "ENCLOSURES", "52"]
    ]


    t_toc = doc.add_table(rows=len(toc_data) + 1, cols=3)
    t_toc.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_toc)
    
    t_toc.rows[0].cells[0].text = "CHAPTER NO"
    t_toc.rows[0].cells[1].text = "TITLE"
    t_toc.rows[0].cells[2].text = "PAGE NO"
    for c in t_toc.rows[0].cells:
        set_cell_background(c, "2C3E50")
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
            r.font.bold = True
            r.font.color.rgb = RGBColor(255, 255, 255)

    for idx, (c_num, c_title, p_num) in enumerate(toc_data):
        row = t_toc.rows[idx + 1]
        row.cells[0].text = c_num
        row.cells[1].text = c_title
        row.cells[2].text = p_num
        bg_col = "F8F9FA" if idx % 2 == 1 else "FFFFFF"
        for c_i, cell in enumerate(row.cells):
            set_cell_background(cell, bg_col)
            set_cell_margins(cell, top=60, bottom=60, left=100, right=100)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 1 else WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
                if c_num != "" or "CHAPTER" in c_title or "APPENDIX" in c_title or c_title in ["ABSTRACT", "CONCLUSION AND FUTURE WORK", "REFERENCES"]:
                    r.font.bold = True
                r.font.color.rgb = RGBColor(20, 20, 20)

    for row in t_toc.rows:
        row.cells[0].width = Inches(1.3)
        row.cells[1].width = Inches(4.3)
        row.cells[2].width = Inches(0.9)

    # 3. LIST OF FIGURES
    doc.add_page_break()
    p_lof_title = doc.add_paragraph()
    p_lof_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_lof_title.paragraph_format.space_before = Pt(18)
    p_lof_title.paragraph_format.space_after = Pt(18)
    r_lof = p_lof_title.add_run("LIST OF FIGURES")
    r_lof.font.name = "Times New Roman"
    r_lof.font.size = Pt(16)
    r_lof.font.bold = True

    lof_data = [
        ["Figure 4.1", "End-to-End System Architecture: Physical Sensing, EdgeEngine Ingestion Pipeline, Ledoit-Wolf Mahalanobis Anomaly Engine, Modbus TCP PLC Server, and Streamlit Dashboard.", "17"],
        ["Figure 6.1", "Tri-State Alarm Finite State Machine with Temporal Debounce Hysteresis: Normal, Warning, and Alarm State Transition Logic.", "26"],
        ["Figure 7.1", "Project Execution Gantt Chart: 16-Week Milestone Timeline Spanning August 2026 to November 2026.", "31"],
        ["Figure 9.1", "Empirical Detection Rates Across All 16 P2 Benchmark Bearings: Perfect False Alarm Suppression on Healthy and High Detection on Real Fatigue.", "38"],
        ["Figure 9.2", "Comparative AUROC Across Sensor Modalities: 64 kHz Vibration Demonstrates Superiority Over Stator Current and Fusion Across All Folds.", "39"],
        ["Figure 9.3", "Per-Window Edge Inference Latency Distribution vs. Hard Real-Time 250 ms Ingestion Deadline (Demonstrating 99.5% Headroom).", "41"],
        ["Figure B.1", "Streamlit Operator Diagnostic Dashboard: Real-Time High-Contrast KPI Cards Displaying Asset Health (34.2%), Anomaly Score (28.42), Alarm State (ALARM), and Edge Execution Latency (1.14 ms).", "49"],
        ["Figure B.2", "Real-Time Telemetry Timeline Displays: Top Chart Depicting Live Anomaly Score vs. Q95 Decision Threshold (18.95); Bottom Chart Depicting Synchronous Vibration Signal RMS (g).", "49"],
        ["Figure B.3", "Industrial Modbus TCP PLC Server Telemetry Interface: Real-Time Inspection Table of Holding Registers (HR0 to HR8) and Discrete Annunciator / Trip Coils (Coil 0 and Coil 1).", "50"],
        ["Figure B.4", "Native Edge CLI Runner Terminal Execution Output (`run_edge_demo.py`): Real-Time Per-Window Streaming Telemetry, Latency Profiling, and Automated Circuit Breaker Trip Actuation.", "50"],
        ["Figure B.5", "Production Docker Container Edge Execution Output (`docker/edge_runner.py`): Multi-Stage Python 3.11-Slim Runtime with Enforced CPU/Memory Limits and ISO 8601 Clock Synchronization.", "51"]
    ]


    t_lof = doc.add_table(rows=len(lof_data) + 1, cols=3)
    t_lof.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_lof)
    t_lof.rows[0].cells[0].text = "FIGURE NO."
    t_lof.rows[0].cells[1].text = "FIGURE CAPTION"
    t_lof.rows[0].cells[2].text = "PAGE NO."
    for c in t_lof.rows[0].cells:
        set_cell_background(c, "2C3E50")
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
            r.font.bold = True
            r.font.color.rgb = RGBColor(255, 255, 255)

    for idx, (f_num, f_cap, p_num) in enumerate(lof_data):
        row = t_lof.rows[idx + 1]
        row.cells[0].text = f_num
        row.cells[1].text = f_cap
        row.cells[2].text = p_num
        bg_col = "F8F9FA" if idx % 2 == 1 else "FFFFFF"
        for c_i, cell in enumerate(row.cells):
            set_cell_background(cell, bg_col)
            set_cell_margins(cell, top=60, bottom=60, left=100, right=100)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 1 else WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
                if c_i == 0:
                    r.font.bold = True
                r.font.color.rgb = RGBColor(20, 20, 20)

    for row in t_lof.rows:
        row.cells[0].width = Inches(1.3)
        row.cells[1].width = Inches(4.3)
        row.cells[2].width = Inches(0.9)

    # 4. LIST OF TABLES
    doc.add_page_break()
    p_lot_title = doc.add_paragraph()
    p_lot_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_lot_title.paragraph_format.space_before = Pt(18)
    p_lot_title.paragraph_format.space_after = Pt(18)
    r_lot = p_lot_title.add_run("LIST OF TABLES")
    r_lot.font.name = "Times New Roman"
    r_lot.font.size = Pt(16)
    r_lot.font.bold = True

    lot_data = [
        ["Table 1.1", "Comprehensive Structural Organization of the Project Report", "6"],
        ["Table 2.1", "Systematic Comparison of Condition Monitoring and Fault Detection Methodologies", "11"],
        ["Table 3.1", "Research Gap-to-Proposed Solution Traceability Matrix", "15"],
        ["Table 4.1", "Mathematical Definitions of 10-Dimensional Edge Vibration Feature Set", "18"],
        ["Table 5.1", "Technical Objectives, Quantitative Targets, and Verifiable Success Criteria", "23"],
        ["Table 6.1", "Industrial Modbus TCP Register Mapping and Communication Specifications", "27"],
        ["Table 7.1", "Work Breakdown Structure (WBS) and Phase-wise Milestone Schedule", "30"],
        ["Table 7.2", "Comprehensive Project Risk Assessment and Technical Mitigation Strategies", "31"],
        ["Table 8.1", "Objective-to-Outcome Traceability and Validation Matrix", "34"],
        ["Table 9.1", "Empirical P2 Holdout Evaluation Results Across Real Fatigue and Healthy Bearings", "36"],
        ["Table 9.2", "Cross-Modal AUROC Performance Comparison (Vibration vs Phase Current vs Early Fusion)", "39"],
        ["Table 9.3", "Hardware Resource Utilization and Edge Execution Latency Profiling", "40"],
        ["Table 9.4", "Regression and System Verification Test Suite Summary (118/118 Passed)", "42"],
        ["Table C.1", "Sustainable Development Goals (SDG) Alignment and Impact Matrix", "52"]
    ]


    t_lot = doc.add_table(rows=len(lot_data) + 1, cols=3)
    t_lot.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_lot)
    t_lot.rows[0].cells[0].text = "TABLE NO."
    t_lot.rows[0].cells[1].text = "TABLE CAPTION"
    t_lot.rows[0].cells[2].text = "PAGE NO."
    for c in t_lot.rows[0].cells:
        set_cell_background(c, "2C3E50")
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
            r.font.bold = True
            r.font.color.rgb = RGBColor(255, 255, 255)

    for idx, (t_num, t_cap, p_num) in enumerate(lot_data):
        row = t_lot.rows[idx + 1]
        row.cells[0].text = t_num
        row.cells[1].text = t_cap
        row.cells[2].text = p_num
        bg_col = "F8F9FA" if idx % 2 == 1 else "FFFFFF"
        for c_i, cell in enumerate(row.cells):
            set_cell_background(cell, bg_col)
            set_cell_margins(cell, top=60, bottom=60, left=100, right=100)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 1 else WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
                if c_i == 0:
                    r.font.bold = True
                r.font.color.rgb = RGBColor(20, 20, 20)

    for row in t_lot.rows:
        row.cells[0].width = Inches(1.3)
        row.cells[1].width = Inches(4.3)
        row.cells[2].width = Inches(0.9)

    # 5. ABBREVIATIONS
    doc.add_page_break()
    p_abb_title = doc.add_paragraph()
    p_abb_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abb_title.paragraph_format.space_before = Pt(18)
    p_abb_title.paragraph_format.space_after = Pt(18)
    r_abb = p_abb_title.add_run("ABBREVIATIONS")
    r_abb.font.name = "Times New Roman"
    r_abb.font.size = Pt(16)
    r_abb.font.bold = True

    abbreviations = [
        ("AE", "Acoustic Emission"),
        ("AI", "Artificial Intelligence"),
        ("API", "Application Programming Interface"),
        ("ARM", "Advanced RISC Machine"),
        ("AUROC", "Area Under Receiver Operating Characteristic"),
        ("AVX", "Advanced Vector Extensions"),
        ("BLAS", "Basic Linear Algebra Subprograms"),
        ("BPFI", "Ball Pass Frequency Inner Race"),
        ("BPFO", "Ball Pass Frequency Outer Race"),
        ("BSF", "Ball Spin Frequency"),
        ("CBM", "Condition-Based Maintenance"),
        ("CI", "Continuous Integration"),
        ("CLI", "Command Line Interface"),
        ("CNN", "Convolutional Neural Network"),
        ("CPU", "Central Processing Unit"),
        ("CSV", "Comma-Separated Values"),
        ("CWRU", "Case Western Reserve University"),
        ("DAQ", "Data Acquisition"),
        ("DCS", "Distributed Control System"),
        ("DFT", "Discrete Fourier Transform"),
        ("DMA", "Direct Memory Access"),
        ("DSP", "Digital Signal Processing"),
        ("EDM", "Electrical Discharge Machining"),
        ("EPRI", "Electric Power Research Institute"),
        ("FFT", "Fast Fourier Transform"),
        ("FIFO", "First In, First Out"),
        ("FLOPs", "Floating-Point Operations"),
        ("FSM", "Finite State Machine"),
        ("FTF", "Fundamental Train Frequency"),
        ("HFRT", "High-Frequency Resonance Technique"),
        ("HMI", "Human-Machine Interface"),
        ("HR", "Holding Register"),
        ("IEEE", "Institute of Electrical and Electronics Engineers"),
        ("IEPE", "Integrated Electronics Piezo-Electric"),
        ("IIoT", "Industrial Internet of Things"),
        ("IPC", "Industrial Personal Computer"),
        ("ISO", "International Organization for Standardization"),
        ("JSON", "JavaScript Object Notation"),
        ("KPI", "Key Performance Indicator"),
        ("LAPACK", "Linear Algebra Package"),
        ("LSTM", "Long Short-Term Memory"),
        ("MCC", "Motor Control Center"),
        ("MCSA", "Motor Current Signature Analysis"),
        ("MCU", "Microcontroller Unit"),
        ("ML", "Machine Learning"),
        ("MTBF", "Mean Time Between Failures"),
        ("OPC UA", "Open Platform Communications Unified Architecture"),
        ("OT", "Operational Technology"),
        ("PdM", "Predictive Maintenance"),
        ("PLC", "Programmable Logic Controller"),
        ("PSD", "Power Spectral Density"),
        ("RAM", "Random Access Memory"),
        ("RMS", "Root Mean Square"),
        ("ROC", "Receiver Operating Characteristic"),
        ("RPM", "Revolutions Per Minute"),
        ("RTD", "Resistance Temperature Detector"),
        ("SCADA", "Supervisory Control and Data Acquisition"),
        ("SDG", "Sustainable Development Goals"),
        ("SIMD", "Single Instruction, Multiple Data"),
        ("SNR", "Signal-to-Noise Ratio"),
        ("SRAM", "Static Random-Access Memory"),
        ("TCP", "Transmission Control Protocol"),
        ("TinyML", "Tiny Machine Learning"),
        ("UI", "User Interface"),
        ("USN", "University Seat Number"),
        ("VFD", "Variable Frequency Drive"),
        ("WBS", "Work Breakdown Structure")
    ]

    t_abb = doc.add_table(rows=len(abbreviations) + 1, cols=2)
    t_abb.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t_abb)
    t_abb.rows[0].cells[0].text = "Abbreviation"
    t_abb.rows[0].cells[1].text = "Full Form"
    for c in t_abb.rows[0].cells:
        set_cell_background(c, "2C3E50")
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
            r.font.bold = True
            r.font.color.rgb = RGBColor(255, 255, 255)

    for idx, (abbr, full) in enumerate(abbreviations):
        row = t_abb.rows[idx + 1]
        row.cells[0].text = abbr
        row.cells[1].text = full
        bg_col = "F8F9FA" if idx % 2 == 1 else "FFFFFF"
        for c_i, cell in enumerate(row.cells):
            set_cell_background(cell, bg_col)
            set_cell_margins(cell, top=50, bottom=50, left=100, right=100)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_i == 0 else WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
                if c_i == 0:
                    r.font.bold = True
                r.font.color.rgb = RGBColor(20, 20, 20)

    for row in t_abb.rows:
        row.cells[0].width = Inches(1.8)
        row.cells[1].width = Inches(4.7)

    print("Part B preliminaries populated successfully.")

    # -------------------------------------------------------------------------
    # PART C: MAIN REPORT BODY (ARABIC PAGE NUMBERING)
    # -------------------------------------------------------------------------
    sec_c = doc.add_section(WD_SECTION_START.NEW_PAGE)
    sec_c.top_margin = Inches(1.0)
    sec_c.bottom_margin = Inches(1.0)
    sec_c.left_margin = Inches(1.25)
    sec_c.right_margin = Inches(1.0)

    # Configure Arabic page numbering starting at 1
    sectPr_c = sec_c._sectPr
    pgNumType_c = parse_xml(r'<w:pgNumType %s w:fmt="decimal" w:start="1"/>' % nsdecls('w'))
    sectPr_c.append(pgNumType_c)

    # Unlink header and footer
    sec_c.header.is_linked_to_previous = False
    sec_c.footer.is_linked_to_previous = False

    # Header: Right-aligned italic title
    p_hdr_c = sec_c.header.paragraphs[0]
    p_hdr_c.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_hdr_c = p_hdr_c.add_run("Edge AI-Powered PLC Anomaly Detection for Industrial Motor Drive Systems")
    r_hdr_c.font.name = "Times New Roman"
    r_hdr_c.font.size = Pt(9)
    r_hdr_c.font.italic = True
    r_hdr_c.font.color.rgb = RGBColor(120, 120, 120)

    # Footer: Presidency University + Middle/Right Page Number with top border line
    p_ftr_c = sec_c.footer.paragraphs[0]
    p_ftr_c.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    
    # Add top border line to footer paragraph
    pPr_ftr = p_ftr_c._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:top w:val="single" w:sz="6" w:space="2" w:color="A0A0A0"/></w:pBdr>')
    pPr_ftr.append(pBdr)
    
    r_ftr_left = p_ftr_c.add_run("Presidency School of Computer Science and Engineering, Presidency University.\t\tPage ")
    r_ftr_left.font.name = "Times New Roman"
    r_ftr_left.font.size = Pt(9)
    r_ftr_left.font.color.rgb = RGBColor(100, 100, 100)
    
    # Add Page number field
    fldSimple_c = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls('w'))
    p_ftr_c._p.append(fldSimple_c)

    # Populate Chapters 1 to 9, Conclusion, References, and Appendices A to C
    helpers = {
        'add_body_p': add_body_p,
        'add_chap_heading': add_chap_heading,
        'add_sec_heading': add_sec_heading,
        'add_subsec_heading': add_subsec_heading,
        'add_figure': add_figure,
        'add_table_custom': add_table_custom,
        'add_equation_block': add_equation_block,
        'add_placeholder_run': add_placeholder_run
    }
    
    populate_report_body(doc, helpers)
    print("Part C chapters and appendices populated successfully.")

    doc.save(output_docx_path)
    print(f"Project Report saved successfully to: {output_docx_path}")

if __name__ == "__main__":
    main()
