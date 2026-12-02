# B.Tech Project Report — Post-Generation Checklist & Documentation

**Project Title:** EDGE AI-POWERED PLC ANOMALY DETECTION FOR INDUSTRIAL MOTOR DRIVE SYSTEMS  
**Institution:** Presidency University, Bengaluru  
**Department:** Presidency School of Computer Science and Engineering (PSCS)  
**Academic Year:** 2026–2027  
**Degree:** Bachelor of Technology in Computer Engineering  
**Submission Date:** 28-11-2026  
**Generated Document:** `report_output/Project_Report.docx`  
**Generated PDF:** `report_output/Project_Report.pdf` (68 Pages, Word 2016 Native COM Export)

---

## 1. Actionable Placeholders Checklist (To Be Filled Before Final Submission)

All placeholders in the report are formatted with **bold crimson red text and yellow highlight** inside square brackets (e.g., `[STUDENT 1 NAME – USN]`) for effortless visual identification and replacement in Microsoft Word.

| Item | Location in Report | Placeholder Tag | Required Action / Description |
|---|---|---|---|
| **Student 1 Name & USN** | Cover Page (p. 1), Bonafide (p. 2), Viva-Voce (p. 3), Declaration (p. 4), Ack (p. 5) | `[STUDENT 1 NAME – USN]` | Replace with Student 1 Full Name and University Seat Number (e.g., `RAHUL SHARMA – 20231CSE0001`). |
| **Student 2 Name & USN** | Cover Page (p. 1), Bonafide (p. 2), Viva-Voce (p. 3), Declaration (p. 4), Ack (p. 5) | `[STUDENT 2 NAME – USN]` | Replace with Student 2 Full Name and University Seat Number (e.g., `PRIYA VERMA – 20231CSE0002`). |
| **Student 3 Name & USN** | Cover Page (p. 1), Bonafide (p. 2), Viva-Voce (p. 3), Declaration (p. 4), Ack (p. 5) | `[STUDENT 3 NAME – USN]` | Replace with Student 3 Full Name and University Seat Number (e.g., `AMIT KUMAR – 20231CSE0003`). |
| **Project Guide Name & Designation** | Cover Page (p. 1), Bonafide (p. 2, Table 0), Ack (p. 5) | `[GUIDE NAME – DESIGNATION, PSCS]` | Replace with Internal Project Guide Name & Title (e.g., `Dr. Ramesh Babu, Associate Professor, PSCS`). |
| **Student Signatures** | Declaration (p. 4) | `Student 1/2/3 Signature` | Physical ink signature or digitized digital signature above each name. |
| **Guide Signature** | Bonafide Certificate (p. 2, Table 0) | Guide Signature Box | Physical signature of project guide before viva. |
| **HOD & Coordinator Signatures** | Bonafide Certificate (p. 2, Table 0) | Ms. Sumita Guddin & Dr. Gopal K Shyam | Official institutional signatures. |
| **External/Internal Examiners** | Viva-Voce Certificate (p. 3, Table 1) | Examiner 1 & Examiner 2 | To be signed by examiners on the examination date (28-11-2026). |
| **Publication Proof** | Appendix C.2 (p. 53) | `[INSERT PUBLICATION / CONFERENCE PRESENTATION CERTIFICATES HERE]` | Insert scan of accepted IEEE conference or journal paper / presentation certificate. |
| **Awards / Achievements** | Appendix C.3 (p. 53) | `[INSERT PROJECT AWARDS / RECOGNITION CERTIFICATES HERE]` | Insert project exhibition / hackathon certificate (or remove section if none). |
| **Plagiarism Report** | Appendix C.4 (p. 53) | `[INSERT OFFICIAL PLAGIARISM / SIMILARITY INDEX REPORT HERE]` | Insert official Turnitin / DrillBit digital certificate showing Similarity Index < 10%. |

---

## 2. Template-Instruction Conflict Resolutions

During document generation, minor discrepancies between the university instruction sheet and template files were identified and resolved strictly according to official template priority:

1. **Heading Typography & Font Size:**
   - *Instruction Sheet (`Project_Report_Instructions.docx`):* Recommends Chapter 18 pt, Section 16 pt, Subsection 14 pt, Body 12 pt.
   - *Actual Content Template (`PART-C_CONTENT.docx`):* Enforces Chapter 16 pt, Section 14 pt, Subsection 12 pt, Body 12 pt.
   - *Resolution:* Followed `PART-C_CONTENT.docx` (the authoritative template file). All Chapter headings are 16 pt bold centered, Section headings are 14 pt bold left, Subsection headings are 12 pt bold left, and Body text is 12 pt Times New Roman, 1.5 line spaced, fully justified.
2. **Page Numbering Alignment & Starting Index:**
   - *Instruction Sheet:* Mandates page numbers in footer middle, Roman numerals for preliminaries, and Arabic starting from 1 for Chapter 1.
   - *Template File (`PART-C_CONTENT.docx`):* Configures footer with a top border line (`thinThickSmallGap`), institutional text `Presidency School of Computer Science and Engineering, Presidency University.` and right-aligned page number.
   - *Resolution:* Retained the institutional footer text and top border line from `PART-C_CONTENT.docx`, with right/center page numbers. Roman page numbering is applied across Part B (Abstract, TOC, List of Figures, List of Tables, Abbreviations), and Arabic page numbering strictly starts at Page 1 on Chapter 1.
3. **Chapter Structural Continuity:**
   - *Sample PDF (`final_report_Kuldeep.pdf`):* Introduced non-standard chapters (Chapters 10 to 23).
   - *Resolution:* Strictly rejected extra chapter numbers. Adhered 100% to Chapters 1–9 as defined in `PART-C_CONTENT.docx`:
     - Chapter 1: Introduction
     - Chapter 2: Literature Survey
     - Chapter 3: Research Gaps of Existing Methods
     - Chapter 4: Proposed Methodology
     - Chapter 5: Objectives
     - Chapter 6: System Design & Implementation
     - Chapter 7: Timeline for Execution of Project (Gantt Chart)
     - Chapter 8: Outcomes
     - Chapter 9: Results and Discussions
     - Conclusion and Future Work
     - References (30 IEEE citations)
     - Appendix A: Pseudocode
     - Appendix B: Screenshots
     - Appendix C: Enclosures

---

## 3. Project Technical Scope and Assumptions

1. **One-Class Unsupervised Anomaly Detection:**
   The system is formulated strictly as an unsupervised anomaly detector identifying deviation from calibrated healthy baseline behavior. It does not perform multi-class fault classification (e.g., distinguishing inner race spalls from outer race defects) or remaining useful life (RUL) prognostic regression.
2. **Sensor Modality Roles:**
   - *64 kHz Mechanical Vibration:* Primary decision modality driving feature extraction and Ledoit-Wolf Mahalanobis distance scoring.
   - *4 kHz Motor Stator Currents ($I_1, I_2$) and Temperature:* Retained strictly for operator contextual display in the Modbus PLC registers and Streamlit dashboard. Cross-validation proved stator current achieves poor AUROC (0.3150) due to load torque masking.
3. **Dataset & Partitioning:**
   Evaluated on the Paderborn University bearing benchmark across 32 bearings. Zero-leakage grouped partitioning is strictly enforced (P1 cross-validation folds and P2 holdout across 16 unseen bearings: 2 healthy, 14 real accelerated fatigue).
4. **Baseline Calibration & Threshold:**
   Calibrated on healthy bearing K001 under condition `N15_M07_F10`. Decision threshold $Q_{95} = 18.95$ is derived from healthy validation bearing K004, achieving 100% false alarm rejection (0.0% false alarms) on holdout bearings K005 and K006.
5. **C3 Frequency Spectral Tracking Status:**
   Envelope analysis / characteristic defect frequency tracking (C3: BPFO/BPFI) was not evaluated or implemented in v1/v2 pipelines and is formally documented as future work in Chapter 10.

---

## 4. Verification & Build Artifacts Summary

| Artifact File | Description | Status |
|---|---|---|
| `report_output/Project_Report.docx` | Master Microsoft Word document (Part A + B + C) | **Generated & Verified (2.7 MB, 68 Pages)** |
| `report_output/Project_Report.pdf` | University-grade PDF exported via Word 2016 COM | **Generated & Verified (68 Pages)** |
| `report_build/figures/fig_4_1_system_architecture.png` | End-to-end system architecture block diagram (300 DPI) | **Verified** |
| `report_build/figures/fig_6_1_state_machine.png` | Tri-state alarm debounce state machine (300 DPI) | **Verified** |
| `report_build/figures/fig_7_1_gantt_chart.png` | 16-week project execution Gantt chart (300 DPI) | **Verified** |
| `report_build/figures/fig_9_1_p2_detection_rate.png` | P2 holdout detection rates across 16 bearings (300 DPI) | **Verified** |
| `report_build/figures/fig_9_2_auroc_modalities.png` | Cross-modal AUROC comparison bar chart (300 DPI) | **Verified** |
| `report_build/figures/fig_9_3_edge_latency.png` | Edge execution latency distribution vs 250 ms deadline | **Verified** |
| `report_build/screenshots/fig_b_1_dashboard_kpis.png` | Streamlit operator dashboard KPI cards (300 DPI) | **Verified** |
| `report_build/screenshots/fig_b_2_timeline_charts.png` | Real-time anomaly score and RMS timeline charts | **Verified** |
| `report_build/screenshots/fig_b_3_plc_modbus_status.png` | Industrial Modbus TCP PLC holding register table | **Verified** |
| `report_build/screenshots/fig_b_4_terminal_demo_runner.png` | Native CLI streaming runner terminal execution output | **Verified** |
| `report_build/screenshots/fig_b_5_docker_runner.png` | Production Docker container runtime and resource logs | **Verified** |
| `report_build/build_complete_report.py` | Automated report compilation script | **Verified** |
| `report_build/convert_to_pdf.ps1` | PowerShell Word COM PDF export & field refresh script | **Verified** |
