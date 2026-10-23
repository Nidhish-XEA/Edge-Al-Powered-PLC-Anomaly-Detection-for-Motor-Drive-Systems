'''"""Chapters 1 to 6 of the Academic Project Report.

Covers:
- Chapter 1: Introduction (1.1 - 1.13)
- Chapter 2: Problem Statement and Requirements (2.1 - 2.12)
- Chapter 3: Literature Review and Technical Background
- Chapter 4: System Architecture and Overall Design (4.1 - 4.13)
- Chapter 5: Dataset Description and Data Management (5.1 - 5.18)
- Chapter 6: Data Preprocessing and Feature Engineering
"""
from __future__ import annotations

from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from src.report_builder import ReportBuilder


def build_chapters_1_to_6(rb: ReportBuilder) -> None:
    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    rb.add_h1("CHAPTER 1: INTRODUCTION")

    rb.add_h2("1.1 Application Domain and Industrial Context")
    rb.add_p(
        "Electric induction motors and automated motor drive systems represent the foundational workhorses of modern industrial infrastructure. "
        "From continuous manufacturing lines, petrochemical centrifugal pumps, and mining conveyors to automated robotic assembly cells and power generation "
        "auxiliaries, three-phase squirrel-cage induction motors drive the vast majority of electro-mechanical operations worldwide. Within automated factories "
        "and process plants, these drives are centrally orchestrated by Programmable Logic Controllers (PLCs), Industrial Personal Computers (IPCs), "
        "and supervisory SCADA systems. Over the past decade, the rapid adoption of the Industry 4.0 paradigm has accelerated the demand for intelligent, "
        "automated condition monitoring to transition maintenance regimes from reactive breakdown repairs and conservative scheduled preventive overhauls "
        "toward real-time Predictive Maintenance (PdM)."
    )

    rb.add_h2("1.2 Background and Motivation")
    rb.add_p(
        "Among all electro-mechanical subsystems within rotating machinery, rolling-element bearings are statistically the single most vulnerable component. "
        "Extensive empirical surveys conducted by the Electric Power Research Institute (EPRI) and the IEEE Industry Applications Society demonstrate that "
        "between 40% and 51% of all industrial induction motor failures originate directly from rolling-element bearing degradation. Bearings operate under "
        "continuous cyclic mechanical stress, thermal variations, contamination, and dynamic load fluctuations. The failure of a critical drive bearing "
        "frequently triggers cascading mechanical damage—including rotor eccentricity, stator rub, winding insulation destruction, and catastrophic drive seizure. "
        "In high-throughput sectors such as automotive manufacturing, steel rolling mills, and oil refining, an unscheduled motor breakdown can result in "
        "downtime costs exceeding tens of thousands of dollars per hour, alongside severe occupational safety hazards."
    )

    rb.add_h2("1.3 The Real-World Engineering Problem")
    rb.add_p(
        "Despite decades of condition monitoring research, implementing effective, automated bearing diagnostic systems directly on industrial plant floors "
        "remains an unresolved challenge. Contemporary condition monitoring in industrial practice suffers from two major practical bottlenecks: "
        "(1) Reliance on manual periodic route-based vibration measurements by specialized vibration analysts using handheld data collectors, which is labor-intensive, "
        "infrequent, and incapable of detecting rapid incipient catastrophic failures between inspection intervals; and "
        "(2) Modern cloud-based Industrial IoT (IIoT) architectures that stream high-bandwidth raw sensor signals to remote cloud servers for heavy artificial "
        "intelligence inference. Transmitting raw vibration signals sampled at tens of kilohertz (e.g., 64,000 samples per second per channel) across factory network "
        "gateways imposes severe bandwidth saturation, high recurring cloud storage and computing costs, vulnerability to external network downtime, and unacceptable "
        "latency delays for real-time plant safety interlocks."
    )

    rb.add_h2("1.4 Importance of Unsupervised Anomaly Detection")
    rb.add_p(
        "In academic literature, bearing fault diagnosis is predominantly framed as a multi-class supervised classification problem, where complex deep convolutional "
        "neural networks (CNNs) or vision transformers are trained to classify specific damage types (e.g., inner race flaking, outer race pitting, ball spalling) "
        "and fault severity levels. However, in real-world industrial installations, supervised classification is fundamentally impractical. An industrial plant "
        "rarely, if ever, possesses pre-labeled historical run-to-failure vibration datasets covering every conceivable damage category for every operating speed "
        "and load. Machines operate in a healthy state for 99.9% of their operating lifespan. When damage does occur, it manifests as complex, combined, "
        "and non-stationary physical wear that rarely matches idealized synthetic laboratory faults. Consequently, practical industrial monitoring demands "
        "an unsupervised one-class anomaly detection formulation: models must be trained strictly on readily available baseline healthy operating data, "
        "detecting any statistically significant deviation without requiring prior exposure to fault signatures."
    )

    rb.add_h2("1.5 Limitations of Conventional Approaches")
    rb.add_p(
        "Existing on-premise industrial monitoring methods exhibit pronounced technical limitations:"
    )
    rb.add_bullet(
        "Standard industrial standards (such as ISO 10816 / ISO 20816) rely on scalar overall RMS velocity or acceleration thresholds. "
        "While simple, broad-band RMS is insensitive to incipient, localized fatigue micro-spalls, only triggering warnings when massive metal spalling has "
        "already occurred and catastrophic failure is imminent.",
        bold_prefix="Scalar RMS and Crest Factor Thresholding: "
    )
    rb.add_bullet(
        "Classical spectral analysis requires expert knowledge of precise motor rotational speeds, bearing internal geometries (pitch diameter, ball diameter, "
        "contact angle, number of rolling elements), and kinematic frequency equations (BPFO, BPFI, BSF, FTF). In variable-speed inverter-driven motors, "
        "speed fluctuations smear spectral peaks, rendering stationary Fourier line tracking unreliable without costly high-resolution shaft encoders.",
        bold_prefix="Manual Envelope and Fourier Spectral Tracking: "
    )
    rb.add_bullet(
        "Deep neural networks (e.g., ResNet, LSTM, Transformer architectures) typically demand megabytes to gigabytes of parameter storage, complex floating-point "
        "matrix engines, and specialized GPU/NPU acceleration. Such architectures cannot run deterministically inside standard industrial PLCs or low-cost "
        "microcontrollers that operate with tightly constrained internal RAM (under 512 KB to 1 MB) and low clock frequencies (100–400 MHz).",
        bold_prefix="Heavy Deep Learning Architectures: "
    )

    rb.add_h2("1.6 Motivation for Selected Mathematical Methods")
    rb.add_p(
        "To reconcile the conflicting demands of high statistical sensitivity, mathematical rigor, and minimal edge computational footprint, this project "
        "adopts an unsupervised multivariate statistical learning framework based on regularized Mahalanobis distance with Ledoit-Wolf covariance shrinkage. "
        "By condensing high-frequency continuous vibration streams into compact, physically meaningful 13-dimensional time-frequency feature vectors (capturing "
        "both non-Gaussian impulsive temporal dynamics and energy redistribution across eight logarithmic frequency octaves), the system establishes an empirical "
        "baseline of healthy operation. The application of the Ledoit-Wolf shrinkage theorem guarantees that the estimated covariance matrix is well-conditioned, "
        "positive-definite, and invertable even under finite sample counts and multicollinear spectral bands. Crucially, pre-inverting the covariance matrix offline "
        "transforms real-time inference into a single vector-matrix quadratic form calculation ($d_M^2 = (z - \\mu)^T P (z - \\mu)$), completely eliminating online "
        "matrix inversions and iterative optimization."
    )

    rb.add_h2("1.7 Overview of the Proposed System")
    rb.add_p(
        "The complete developed system constitutes an end-to-end Edge AI pipeline designed to execute deterministically on an industrial edge device coupled to "
        "a PLC. High-rate vibration data is partitioned into 0.25-second (16,000-sample at 64 kHz) temporal windows via a custom streaming windower that accepts "
        "arbitrary chunk sizes. A pure-NumPy inference engine (`EdgeEngine`) extracts 13 statistical and spectral sub-band features, applies healthy standardization, "
        "and evaluates the Mahalanobis distance. An automated debounced finite state machine filters transient mechanical shocks, transitioning between NORMAL, "
        "WARNING, and latched ALARM states. The diagnostic state and telemetry are served to an industrial PLC over the standard Modbus TCP industrial protocol, "
        "enabling real-time interlocking, maintenance scheduling, and live graphical dashboarding."
    )

    rb.add_h2("1.8 Main Objectives")
    rb.add_p(
        "The overarching aim of this research project is to design, implement, experimentally evaluate, and emulate a mathematically rigorous, computationally "
        "lightweight Edge AI anomaly detection system for motor drive bearings that operates strictly without supervised fault data, fits within the memory "
        "and processing constraints of industrial edge hardware, and seamlessly integrates with standard PLC industrial communication protocols."
    )

    rb.add_h2("1.9 Specific Technical Goals")
    rb.add_bullet("Construct a modular, reproducible data ingestion and preprocessing pipeline for the benchmark Paderborn University bearing dataset (32 bearings, 2,559 recordings).", bold_prefix="Goal 1: ")
    rb.add_bullet("Formulate an efficient, pure-NumPy 13-dimensional time-frequency feature extractor operating on 0.25-second streaming vibration windows without external signal processing dependencies.", bold_prefix="Goal 2: ")
    rb.add_bullet("Implement Ledoit-Wolf covariance shrinkage on healthy training data, precomputing the precision matrix to achieve sub-millisecond anomaly distance evaluation.", bold_prefix="Goal 3: ")
    rb.add_bullet("Establish strict, non-arbitrary validation thresholding calibrated to the 95th percentile quantile of healthy validation scores, fixing a target false-alarm rate of ~5%.", bold_prefix="Goal 4: ")
    rb.add_bullet("Evaluate generalization performance across two rigorous regimes: 3-fold grouped cross-validation (Protocol 1) and artificial-to-real damage transfer (Protocol 2).", bold_prefix="Goal 5: ")
    rb.add_bullet("Implement an industrial Modbus TCP PLC simulator with stream-time keyed alarm debouncing and maintenance request coils.", bold_prefix="Goal 6: ")
    rb.add_bullet("Benchmark resource utilization, latency, and memory inside constrained Docker containers (--cpus=1, memory=512m/1g) to establish real-time feasibility under hardware clock slowdowns.", bold_prefix="Goal 7: ")

    rb.add_h2("1.10 Project Scope and Operational Boundaries")
    rb.add_callout(
        "All experimental latency, throughput, and memory numbers reported in this project were measured on a Windows 11 / WSL2 x86_64 desktop emulation environment "
        "and containerized Linux execution. No physical embedded microcontroller or industrial PLC hardware was utilized. The Docker --cpus=1 parameter restricts "
        "Linux CFS scheduler quota time, not processor clock frequency. This system is strictly an anomaly detector; it does not classify fault modes, severity, "
        "or remaining useful life (RUL). Physical edge deployment validation remains future work.",
        title="OPERATIONAL BOUNDARY & HARDWARE DISCLAIMER"
    )

    rb.add_h2("1.11 Intended End-Users and Applications")
    rb.add_p(
        "The developed framework is architected for integration into industrial drive ecosystems, targeting: (1) Industrial automation engineers seeking to embed "
        "autonomous diagnostic intelligence into motor control centers (MCCs) and variable frequency drives (VFDs); (2) Plant maintenance personnel requiring "
        "early warning of bearing fatigue without cloud telemetry dependencies; and (3) Original Equipment Manufacturers (OEMs) of pumps, fans, and compressors "
        "requiring self-contained, royalty-free edge diagnostic firmware."
    )

    rb.add_h2("1.12 Summary of Contributions")
    rb.add_p(
        "The principal engineering and scientific contributions of this project include:"
    )
    rb.add_bullet("Demonstration that a lightweight 13-feature Mahalanobis detector achieves 0.8912 AUROC on real bearing damage while maintaining a 0.04% test false-alarm rate on healthy bearings.", bold_prefix="1. High-Sensitivity Edge Model: ")
    rb.add_bullet("Empirical proof that adding stator current sub-band features (AUROC 0.30) dilutes anomaly sensitivity in Mahalanobis space, justifying a vibration-only edge deployment.", bold_prefix="2. Critical Multimodal Finding: ")
    rb.add_bullet("Implementation of a pure-NumPy streaming engine (`EdgeEngine`) requiring only 1.65 KB of math weights, 439 KB working memory, and ~464 kFLOPs per window.", bold_prefix="3. Ultra-Low Resource Footprint: ")
    rb.add_bullet("Demonstrated containerized real-time factor of 0.00395 (~253× real-time throughput), proving that real-time deadlines hold even under 20× hypothetical hardware clock slowdowns.", bold_prefix="4. Real-Time Execution Margin: ")
    rb.add_bullet("Complete integration with Modbus TCP hosting HR0–HR5 holding registers and Coil 0/1, featuring stream-time invariant alarm debouncing.", bold_prefix="5. Industrial PLC Protocol Integration: ")

    rb.add_h2("1.13 Report Organization")
    rb.add_p(
        "The remainder of this report is structured as follows: Chapter 2 defines the problem statement, functional, and non-functional requirements. "
        "Chapter 3 reviews the theoretical literature regarding bearing dynamics, MCSA, and covariance shrinkage. Chapter 4 presents the end-to-end "
        "system architecture. Chapter 5 details the Paderborn dataset and data management. Chapter 6 describes the streaming preprocessing and feature engineering. "
        "Chapter 7 explains the mathematical methodology and state machine logic. Chapter 8 details the machine learning model implementation. "
        "Chapter 9 presents the multimodal learning and sensor fusion analysis. Chapter 10 covers model training and experimental configuration. "
        "Chapter 11 documents the software implementation and source code structure. Chapter 12 details edge constraints, memory budgeting, and Docker benchmarking. "
        "Chapter 13 outlines experimental evaluation metrics and uncertainty quantification. Chapter 14 presents results, graphical timelines, and sensitivity analyses. "
        "Chapter 15 provides an end-to-end operational execution walkthrough. Chapter 16 discusses findings and industrial trade-offs. Chapter 17 outlines limitations "
        "and future research. Chapter 18 concludes the report."
    )

    # =========================================================================
    # CHAPTER 2: PROBLEM STATEMENT AND REQUIREMENTS
    # =========================================================================
    rb.add_h1("CHAPTER 2: PROBLEM STATEMENT AND REQUIREMENTS")

    rb.add_h2("2.1 Formal Problem Statement")
    rb.add_p(
        "Given a continuous, high-frequency discrete-time vibration signal $x[n] \\in \\mathbb{R}$ acquired from an induction motor bearing housing sampled at "
        "nominal sampling rate $f_s = 64,000\\text{ Hz}$, partition the non-stationary stream into fixed non-overlapping temporal windows of duration "
        "$T_w = 0.25\\text{ s}$ ($N = 16,000\\text{ samples}$). In an unsupervised setting where training data $\\mathcal{D}_{\\text{train}} = \\{x_i\\}_{i=1}^{M}$ "
        "consists strictly of baseline healthy operating windows across variable motor speed and torque regimes, formulate an edge-computable mapping "
        "$\\mathcal{M}: \\mathbb{R}^N \\to \\{0, 1, 2\\}$ that assigns each window an operational state (0: NORMAL, 1: WARNING, 2: ALARM) such that: "
        "(1) The false-alarm rate on unseen healthy operating bearings remains bounded below $\\alpha \\le 0.05$; "
        "(2) Real fatigue damage is detected reliably without prior exposure to damaged training samples; "
        "(3) The total memory footprint does not exceed the static SRAM constraints of industrial edge microcontrollers; and "
        "(4) The per-window inference execution time $T_{\\text{inf}}$ satisfies the strict real-time deadline $T_{\\text{inf}} < T_w = 250\\text{ ms}$."
    )

    rb.add_h2("2.2 Existing Industry Approaches")
    rb.add_p(
        "Current industrial condition monitoring solutions generally occupy two technological extremes. At the lower end, simple analog transmitter sensors "
        "output 4–20 mA current loops proportional to overall RMS vibration velocity (10 Hz – 1 kHz). While highly compatible with legacy PLCs, these devices "
        "completely discard spectral distribution, high-frequency acoustic emissions, and kurtosis spikes characteristic of early micro-spalling. At the higher end, "
        "proprietary IIoT edge gateways capture high-speed raw waveforms and upload them over cellular or Wi-Fi networks to cloud infrastructure running deep learning "
        "analytics. Cloud-dependent solutions introduce severe network latency, ongoing subscription costs, cybersecurity attack surfaces, and a failure mode where "
        "loss of internet connectivity entirely blinds plant protection interlocks."
    )

    rb.add_h2("2.3 Domain Challenges and Transfer Gaps")
    rb.add_p(
        "Developing automated edge anomaly detection for rotating machinery entails formidable domain-specific challenges:"
    )
    rb.add_bullet(
        "Vibration signals undergo complex structural filtering through the bearing rings, mechanical housing, and transducer mounting. Two nominally identical "
        "healthy bearings installed on the same test bench exhibit measurable differences in baseline spectral distribution due to assembly tolerances, lubrication "
        "film thickness, and structural resonance coupling.",
        bold_prefix="Intra-Class Healthy Baseline Variability: "
    )
    rb.add_bullet(
        "Industrial drives operate under dynamically changing speed and load profiles. Changes in mechanical load shift energy across frequency bands, which "
        "can be erroneously flagged as machine damage by simplistic fixed-band monitoring systems.",
        bold_prefix="Operating Condition Sensitivity: "
    )
    rb.add_bullet(
        "Models trained on artificial electric discharge machined (EDM) pits or drilled notches frequently fail to detect naturally propagated fatigue damage. "
        "Artificially cut defects exhibit sharp, repetitive geometric boundaries that produce clean periodic impacts, whereas naturally propagated accelerated "
        "lifetime defects involve broad, distributed spalling, microscopic surface roughness, and erratic acoustic emissions.",
        bold_prefix="Artificial-to-Real Damage Generalization Gap: "
    )

    rb.add_h2("2.4 Proposed Statistical Anomaly Framework")
    rb.add_p(
        "To resolve these challenges, the proposed system adopts a physics-informed multivariate statistical anomaly detector. The continuous signal is segmented "
        "into 250 ms windows, transformed into 13 statistical and spectral sub-band features, normalized against baseline healthy distributions, and projected "
        "into a Mahalanobis distance space. Ledoit-Wolf covariance shrinkage stabilizes the baseline metric space against finite-sample noise. A debounced state "
        "machine ensures robust industrial alarming, while Modbus TCP exposes standardized diagnostics directly to plant control networks."
    )

    rb.add_h2("2.5 Functional Requirements (FR)")
    req_rows = [
        ("FR-1", "Continuous Stream Ingestion", "Ingest raw vibration data in arbitrary-sized chunks (e.g., 1,600 samples) via streaming FIFO buffers without dropping samples."),
        ("FR-2", "Fixed Window Framing", "Segment raw signals into 16,000-sample (0.25 s at 64 kHz) non-overlapping evaluation windows identical to offline windowing."),
        ("FR-3", "Time-Frequency Feature Extraction", "Extract 13 deterministic float32 features per window (5 time-domain statistics and 8 rFFT log sub-band energies)."),
        ("FR-4", "Covariance Shrinkage Model", "Compute multivariate Mahalanobis distance using offline-fitted Ledoit-Wolf precision matrix and healthy centroid vector."),
        ("FR-5", "Calibrated Thresholding", "Evaluate anomaly scores against a calibrated threshold derived from the 95th percentile quantile of healthy validation data."),
        ("FR-6", "Debounced Alarm State Machine", "Implement 3-state logic (NORMAL, WARNING, ALARM) requiring >= 3 consecutive anomalous windows to alarm, and >= 3 to recover."),
        ("FR-7", "Modbus TCP Server Interface", "Serve diagnostic registers HR0–HR5 and discrete coils Coil 0/1 over standard Modbus TCP protocol with a 50 ms scan loop."),
        ("FR-8", "Stream-Time Maintenance Latch", "Latch Coil 1 (Maintenance Request) when ALARM state persists continuously for >= 2.0 s of stream time (8 consecutive windows)."),
    ]
    rb.add_table(["ID", "Requirement Title", "Detailed Functional Description"], req_rows, [Inches(0.8), Inches(1.8), Inches(3.67)])

    rb.add_h2("2.6 Non-Functional Requirements (NFR)")
    nfr_rows = [
        ("NFR-1", "Real-Time Inference Latency", "Per-window feature extraction and scoring must execute in < 250 ms (measured < 1.0 ms on desktop, allowing 250× real-time margin)."),
        ("NFR-2", "Static Memory Constraints", "Total mathematical model parameters must not exceed 2 KB; peak working window scratchpad RAM must remain below 512 KB."),
        ("NFR-3", "Zero Heavy Runtime Dependencies", "Edge inference must execute purely on standard NumPy and Python stdlib, strictly avoiding scikit-learn, scipy, or torch at runtime."),
        ("NFR-4", "Network Independence", "The diagnostic engine must execute entirely locally and offline, functioning autonomously without cloud connectivity."),
        ("NFR-5", "Speed-Invariance of Logic", "PLC alarm debouncing and maintenance latching must key strictly on stream time (samples elapsed), maintaining invariance across replay speeds."),
        ("NFR-6", "Numerical Reproducibility", "The standalone edge engine must reproduce offline scikit-learn reference pipeline Mahalanobis scores within a tolerance of < 1e-6."),
    ]
    rb.add_table(["ID", "Requirement Title", "Detailed Non-Functional Description"], nfr_rows, [Inches(0.8), Inches(1.8), Inches(3.67)])

    rb.add_h2("2.7 Hardware Constraints and Target Platforms")
    rb.add_p(
        "The architecture is designed to target three representative tiers of industrial embedded hardware: "
        "(1) Tier 1: Microcontroller Units (MCUs) such as the ARM Cortex-M7 (STM32H7, 480 MHz, 1 MB SRAM) executing firmware compiled via CMSIS-DSP; "
        "(2) Tier 2: Industrial Single Board Computers (SBCs) and edge gateways such as the Raspberry Pi CM4 or Siemens IOT2050 (quad-core ARM Cortex-A53, 1–2 GB RAM) "
        "running containerized Linux; and "
        "(3) Tier 3: Industrial PCs and smart PLCs (e.g., Beckhoff CX series, Siemens S7-1500 TM NPU) executing automated monitoring software alongside control logic."
    )

    rb.add_h2("2.8 Software Environment and Toolchain")
    rb.add_p(
        "Development and validation are conducted under Python 3.13 on Windows 11 / WSL2. Core development libraries include NumPy (numerical linear algebra), "
        "SciPy (MAT file parsing and filter routines), Scikit-Learn (offline covariance fitting and baseline isolation forests), PyModbus (industrial Modbus TCP server), "
        "and Pytest (automated testing framework with 52 unit/integration tests). Containerized benchmarking is executed inside Docker Desktop utilizing `python:3.12-slim`."
    )

    rb.add_h2("2.9 Computational and Memory Budgets")
    rb.add_p(
        "The mathematical model parameter footprint is strictly budgeted: 13-element centroid vector (104 bytes), 13×13 precision matrix (1,352 bytes), "
        "13-element scaling vector (104 bytes), and 13-element mean vector (104 bytes), totaling 1,664 bytes (~1.65 KB) of uncompressed float64 weights. "
        "Working memory during inference requires buffering 16,000 float32 samples (62.5 KB), performing a real-input FFT generating 8,001 complex64 bins (62.5 KB), "
        "yielding an empirical peak working memory of 438.73 KB. Computational complexity is estimated at ~464,368 FLOPs per window, requiring a sustained computational "
        "rate of only 1.86 MFLOPs/s at 4 windows per second."
    )

    rb.add_h2("2.10 Performance Criteria and Success Metrics")
    rb.add_p(
        "System performance is objectively evaluated against four quantitative criteria: "
        "(1) Area Under the ROC Curve (AUROC) exceeding 0.85 on unseen test bearings; "
        "(2) Healthy test false-alarm rate bounded below 5.0% (target 5% quantile threshold); "
        "(3) Bearing-level detection rate flagging >= 50% of real damage test bearings with >= 50% of windows above threshold; and "
        "(4) Real-Time Factor (RTF = Execution Time / Audio Stream Time) < 0.05, providing a 20× computational execution margin."
    )

    rb.add_h2("2.11 Operational Assumptions and Constraints")
    rb.add_p(
        "The model assumes that baseline healthy operating data can be recorded during initial machine commissioning across representative operating speeds and loads. "
        "It assumes that sensor coupling and mounting rigidity remain constant throughout operation. Vibration is acquired from an accelerometer mounted radially "
        "on the drive-end bearing housing. The sampling clock is assumed nominally at 64,000 Hz."
    )

    rb.add_h2("2.12 Project Boundaries and Emulation Disclaimers")
    rb.add_p(
        "This project establishes mathematical, algorithmic, and software-level proof of concept. The experimental environment consists of offline batch evaluation "
        "and containerized Linux execution on desktop hardware. Physical edge deployment on microcontrollers, fieldbus integration with physical motor hardware, "
        "and long-term plant-floor environmental endurance testing are designated as future industrialization steps."
    )

    # =========================================================================
    # CHAPTER 3: LITERATURE REVIEW AND TECHNICAL BACKGROUND
    # =========================================================================
    rb.add_h1("CHAPTER 3: LITERATURE REVIEW AND TECHNICAL BACKGROUND")

    rb.add_h2("3.1 Mechanics of Rolling-Element Bearing Degradation")
    rb.add_p(
        "Rolling-element bearings are precision mechanical assemblies comprising an inner ring, an outer ring, a set of rolling elements (balls or rollers), "
        "and a retaining cage. In industrial induction motors, deep-groove ball bearings (such as the standard 6205 series) support the rotor shaft, "
        "maintaining precise concentricity within the stator bore while carrying radial and residual axial loads. Bearing degradation initiates through "
        "sub-surface shear stresses under elastohydrodynamic lubrication. Over millions of stress cycles, sub-surface microscopic cracks nucleate at inclusion sites, "
        "propagating upward to the surface to form micro-pitting. As damaged surfaces repeatedly strike rolling elements, localized flaking expands into broad "
        "fatigue spalling. Without timely intervention, spalling accelerates metal debris generation, leading to cage destruction, overheating, rotor eccentricity, "
        "and catastrophic motor seizure."
    )

    rb.add_h2("3.2 Bearing Characteristic Defect Frequencies")
    rb.add_p(
        "When a rolling element traverses a localized defect on a bearing raceway, a sharp mechanical impact occurs, releasing a burst of acoustic and vibrational "
        "energy. Based on bearing internal kinematics, the theoretical impact repetition frequencies are defined as:"
    )
    rb.add_equation("BPFO = (N_b / 2) · f_r · (1 - (d / D) · cos(φ))", "Equation 3.1")
    rb.add_equation("BPFI = (N_b / 2) · f_r · (1 + (d / D) · cos(φ))", "Equation 3.2")
    rb.add_equation("BSF  = (D / (2·d)) · f_r · (1 - ((d / D) · cos(φ))^2)", "Equation 3.3")
    rb.add_equation("FTF  = (1 / 2) · f_r · (1 - (d / D) · cos(φ))", "Equation 3.4")
    rb.add_p(
        "where f_r is the shaft rotational frequency in Hz, N_b is the number of rolling elements, d is the ball diameter, D is the bearing pitch diameter, "
        "and φ is the contact angle. For the 6205 test bearing (N_b = 9, d = 7.94 mm, D = 39.04 mm, φ = 0°), the characteristic kinematic ratios "
        "evaluate to BPFO/f_r ≈ 3.585, BPFI/f_r ≈ 5.415, BSF/f_r ≈ 2.322, and FTF/f_r ≈ 0.398. "
        "In practical industrial machines, mechanical slip, variable dynamic loads, and housing structural transfer paths cause frequency smearing and amplitude modulation, "
        "making fixed kinematic frequency tracking vulnerable in automated monitoring."
    )

    rb.add_h2("3.3 Motor Current Signature Analysis (MCSA)")
    rb.add_p(
        "Motor Current Signature Analysis (MCSA) has been widely researched as a non-invasive diagnostic modality that utilizes existing motor drive stator current "
        "transducers, eliminating external accelerometers. In theory, bearing physical vibrations induce minute periodic air-gap eccentricities and load torque "
        "oscillations. These mechanical fluctuations phase-modulate the stator magnetic flux, producing sideband current components at frequencies:"
    )
    rb.add_equation("f_fault = |f_s ± k · f_vibration|", "Equation 3.5")
    rb.add_p(
        "where f_s is the electrical supply frequency and f_vibration is the characteristic fault frequency. However, extensive experimental "
        "investigations demonstrate that MCSA suffers from severe sensitivity limitations during early-stage bearing damage. Stator currents are heavily dominated "
        "by the fundamental 50/60 Hz line frequency, inverter pulse-width modulation (PWM) switching harmonics, and load torque ripple. The mechanical-to-electrical "
        "transfer function exhibits high attenuation: fault energy coupled into stator currents is typically 60 to 90 dB below the fundamental supply current, "
        "rendering sub-band current analysis ineffective for incipient anomaly detection."
    )

    rb.add_h2("3.4 Unsupervised Anomaly Detection Paradigms")
    rb.add_p(
        "Unsupervised anomaly detection aims to identify patterns in data that do not conform to expected normal behavior without requiring labeled defect data. "
        "Three dominant algorithmic paradigms exist: "
        "(1) Reconstruction-based methods (e.g., Autoencoders, PCA), which train a neural network to reconstruct healthy windows; anomalous windows produce "
        "elevated reconstruction errors. However, autoencoders require substantial matrix multiplication and iterative backpropagation, posing high edge memory demands; "
        "(2) Tree-based partition methods (e.g., Isolation Forest), which isolate anomalies by randomly partitioning feature dimensions. While non-parametric, "
        "Isolation Forests scale poorly with dimensionality, exhibit stochastic decision boundaries, and require hundreds of trees to achieve stability; and "
        "(3) Density-based statistical methods (e.g., Gaussian Mixture Models, Mahalanobis distance), which parameterize healthy distributions probabilistically. "
        "Multivariate Gaussian modeling offers the optimal trade-off: closed-form training, deterministic evaluation, and minimal edge memory."
    )

    rb.add_h2("3.5 Multivariate Gaussian Modeling and Distance Metrics")
    rb.add_p(
        "Under the multivariate normal assumption, a healthy feature vector z in d-dimensional space is governed by the probability density function:"
    )
    rb.add_equation("p(z) = [1 / ((2π)^(d/2) · |Σ|^(1/2))] · exp(-0.5 · (z - μ)^T · Σ^(-1) · (z - μ))", "Equation 3.6")
    rb.add_p(
        "Evaluating log-likelihood is monotonically equivalent to evaluating the squared Mahalanobis distance:"
    )
    rb.add_equation("D_M(z)^2 = (z - μ)^T · Σ^(-1) · (z - μ)", "Equation 3.7")
    rb.add_p(
        "Unlike standard Euclidean distance ||z - μ||^2, the Mahalanobis distance accounts for differences in variance across individual features and "
        "incorporates linear inter-feature correlations via the covariance matrix Σ. When features are correlated (such as adjacent Fourier sub-band energies), "
        "the Mahalanobis metric distorts the distance contour into a hyper-ellipsoid that accurately reflects the statistical boundary of healthy machine operation."
    )

    rb.add_h2("3.6 Ledoit-Wolf Covariance Regularization Theory")
    rb.add_p(
        "A severe classical limitation of multivariate Gaussian modeling is the instability of the empirical sample covariance matrix S when the sample count n "
        "is finite relative to dimension d, or when collinearity exists among features. The sample covariance matrix S = (1 / (n - 1)) · Σ (z_i - z̄)(z_i - z̄)^T "
        "is prone to ill-conditioning: its smallest eigenvalues are systematically underestimated, while its largest eigenvalues are overestimated. Inverting an "
        "ill-conditioned sample covariance matrix dramatically amplifies noise along low-variance directions, causing catastrophic false alarm spikes."
    )
    rb.add_p(
        "To solve this problem, Olivier Ledoit and Michael Wolf (2004) proved an optimal, mathematically non-arbitrary shrinkage estimator. The well-conditioned "
        "covariance matrix Σ_LW is formulated as a convex linear combination of the sample covariance matrix S and a well-conditioned target matrix F:"
    )
    rb.add_equation("Σ_LW = (1 - ρ) · S + ρ · F,   where F = (Tr(S) / d) · I_d", "Equation 3.8")
    rb.add_p(
        "where F is the spherical target matrix (identity scaled by mean variance), and ρ in [0, 1] is the analytically "
        "determined optimal shrinkage intensity that minimizes the expected quadratic loss (Frobenius norm error):"
    )
    rb.add_equation("ρ* = min(1,  Σ ||(z_i - z̄)(z_i - z̄)^T - S||_F^2  /  (n^2 · [Tr(S^2) - (Tr(S)^2 / d)]) )", "Equation 3.9")
    rb.add_p(
        "Ledoit-Wolf shrinkage guarantees that Σ_LW is strictly positive-definite, well-conditioned, and stably invertible without requiring manual "
        "hyperparameter tuning, making it ideally suited for robust industrial condition monitoring."
    )

    rb.add_h2("3.7 Programmable Logic Controllers and Modbus TCP Architecture")
    rb.add_p(
        "Programmable Logic Controllers (PLCs) form the core real-time execution engines in industrial automation. PLCs execute a continuous cyclic scan loop: "
        "(1) Read physical input modules; (2) Execute ladder logic or structured text user programs; (3) Update physical output modules; and (4) Perform "
        "communication diagnostics. Standard PLCs communicate across plant networks via fieldbus and Ethernet protocols. Developed by Modicon in 1979, "
        "Modbus TCP encapsulates standard Modbus industrial protocol frames inside standard TCP/IP packets over port 502 (or custom ports such as 5020). "
        "Modbus defines four distinct memory tables: Discrete Inputs (read-only binary), Coils (read-write binary), Input Registers (read-only 16-bit integers), "
        "and Holding Registers (read-write 16-bit integers). Serving anomaly metrics over Modbus Holding Registers enables direct polling by any industrial "
        "PLC, Human-Machine Interface (HMI), or SCADA terminal without proprietary drivers."
    )

    rb.add_h2("3.8 Edge AI Constraints in Industrial Automation")
    rb.add_p(
        "Deploying artificial intelligence inside industrial control cabinets imposes harsh non-functional constraints: "
        "(1) Deterministic latency: Algorithms must process sensor buffers within fixed cycle deadlines without unpredictable garbage collection pauses; "
        "(2) Extremely limited memory: Industrial edge devices must function reliably without virtual memory paging to flash memory, avoiding flash wear-out; "
        "(3) Zero network dependence: Edge monitoring must remain 100% operational during network outages; and "
        "(4) Explainability: Black-box neural models that produce unexplained false alarms undermine operator trust; statistical distance metrics provide "
        "transparent, interpretable deviation scores."
    )

    rb.add_h2("3.9 Literature Gap Analysis")
    rb.add_p(
        "While academic literature features thousands of deep learning bearing classification papers, a major technological gap separates published research from "
        "industrial reality. The vast majority of published models: (1) Rely on closed-set supervised fault classification on synthetic EDM cuts; "
        "(2) Require high-performance GPU hardware incompatible with industrial edge controllers; (3) Do not validate generalization to naturally propagated "
        "real damage; and (4) Fail to provide practical industrial integration protocols (such as Modbus TCP) or real-time streaming window memory budgeting. "
        "This project directly addresses this gap by engineering a complete, mathematically regularized, pure-NumPy edge engine with verified sub-millisecond latency "
        "and direct PLC Modbus TCP telemetry."
    )

    # =========================================================================
    # CHAPTER 4: SYSTEM ARCHITECTURE AND OVERALL DESIGN
    # =========================================================================
    rb.add_h1("CHAPTER 4: SYSTEM ARCHITECTURE AND OVERALL DESIGN")

    rb.add_h2("4.1 End-to-End System Overview")
    rb.add_p(
        "The complete developed system constitutes an edge-native condition monitoring architecture that bridges the gap between high-speed physical "
        "analog sensor data and industrial factory automation networks. High-rate vibration data is streamed continuously, segmented into temporal windows, "
        "transformed into compact statistical and spectral sub-band representations, normalized, scored against an offline-fitted healthy Mahalanobis baseline, "
        "filtered through a debounced finite state machine, and published directly over Modbus TCP to industrial PLCs and monitoring dashboards."
    )

    rb.add_h2("4.2 High-Level Architecture Block Diagram")
    rb.add_p(
        "The system architecture is structured into four decoupled, modular layers: Data Ingestion Layer, Edge Inference Engine Layer, Industrial PLC Integration Layer, "
        "and Supervisory Visualization Layer. The architecture is illustrated conceptually in Figure 4.1."
    )
    rb.add_callout(
        "[DATA INGESTION LAYER]\n"
        "  Raw Accelerometer (64 kHz) -> Streaming FIFO Buffer -> 16,000-sample (0.25 s) Windows\n"
        "       |\n"
        "       v\n"
        "[EDGE INFERENCE ENGINE LAYER (Pure NumPy)]\n"
        "  13-Feature Extractor (5 Time-Domain + 8 rFFT Log Sub-bands) -> Log10 Band Energy Transform\n"
        "       -> StandardScaler (Offline Healthy Mean & Scale) -> Precision Matrix Quadratic Scoring ((z-mu)^T P (z-mu))\n"
        "       -> Anomaly Decision Threshold (Q95 Calibration) -> Debounced Alarm Finite State Machine\n"
        "       |\n"
        "       v\n"
        "[INDUSTRIAL PLC INTEGRATION LAYER (Modbus TCP)]\n"
        "  Modbus TCP Server (Port 5020, 50 ms Scan Loop) -> HR0..HR5 (Heartbeat, Anomaly Score, Health %, State)\n"
        "       -> Discrete Coils (Coil 0: Alarm Bit, Coil 1: Stream-Time Keyed Maintenance Latch >= 2.0 s)\n"
        "       |\n"
        "       v\n"
        "[SUPERVISORY VISUALIZATION LAYER]\n"
        "  Web & Live Console Dashboard -> Real-time Anomaly Timeline -> Trip Alarms & Telemetry Logging",
        title="FIGURE 4.1: SYSTEM ARCHITECTURE AND COMPONENT INTERACTION PIPELINE"
    )

    rb.add_h2("4.3 Component Subsystems and Responsibilities")
    comp_rows = [
        ("Ingestion & Streaming Windower", "Accepts variable-sized continuous sensor chunks (e.g., 1,600 samples), maintains internal FIFO sample buffers, and emits fixed 16,000-sample windows."),
        ("Time-Frequency Feature Extractor", "Computes 5 time-domain statistics (RMS, peak-to-peak, crest factor, skewness, kurtosis) and 8 log-spaced rFFT sub-band energies via pure NumPy."),
        ("Standardization & Scaling Block", "Applies offline healthy z-score standardization ($z = (x - \\bar{x}) / \\sigma$), scaling dynamic feature variations to zero mean and unit variance."),
        ("Mahalanobis Scoring Engine", "Evaluates statistical distance using the pre-inverted Ledoit-Wolf precision matrix $P = \\Sigma_{\\text{LW}}^{-1}$ without online matrix operations."),
        ("Threshold & Quantile Comparator", "Compares anomaly scores against the calibrated validation threshold $\\tau$, establishing single-window binary threshold flags ($s_t > \\tau$)."),
        ("Debounced Alarm State Machine", "Enforces 3-window alarm persistence (0.75 s) to eliminate false shock alarms, transitioning between NORMAL, WARNING, and ALARM states."),
        ("Modbus TCP Server Simulator", "Hosts industrial registers HR0–HR5 and Coils 0/1 over port 5020; executes a 50 ms cyclic scan loop to update registers and trigger interlocks."),
        ("Maintenance Request Latch Logic", "Tracks cumulative stream time in ALARM state; automatically latches Coil 1 when continuous alarm duration exceeds >= 2.0 s (8 windows)."),
    ]
    rb.add_table(["Subsystem Component", "Primary Operational Responsibilities"], comp_rows, [Inches(2.2), Inches(4.07)])

    rb.add_h2("4.4 Data Flow and Signal Ingestion Architecture")
    rb.add_p(
        "Signal ingestion is strictly designed around a streaming push model. In contrast to batch processing (which loads entire multi-second files into memory), "
        "the streaming pipeline processes data incrementally. An external data source (such as an ADC hardware driver or simulated network stream) feeds successive "
        "1,600-sample chunks (25 ms of audio at 64 kHz). The `StreamingWindower` buffers samples in an internal list. When cumulative samples reach 16,000, "
        "the windower emits a contiguous window array and advances its internal pointer by the hop size (16,000 samples for non-overlapping windows). This guarantees "
        "that edge memory consumption remains strictly constant regardless of total operational streaming duration."
    )

    rb.add_h2("4.5 Software Architecture and Module Separation")
    rb.add_p(
        "The software architecture enforces strict modular separation between offline scientific training and online edge inference: "
        "(1) `src.data.loader`: File parsing, MAT extraction, and metadata indexing; "
        "(2) `src.data.preprocess`: Hardware-agnostic NumPy feature extraction and streaming window buffering; "
        "(3) `src.training`: Offline cross-validation, covariance estimation, shrinkage fitting, and model artifact serialization; "
        "(4) `src.inference`: Zero-dependency, pure-NumPy edge scoring engine (`EdgeEngine`); "
        "(5) `src.plc`: Industrial Modbus TCP server simulator and client communication helpers; and "
        "(6) `src.evaluation`: Benchmark diagnostics, bootstrap confidence intervals, and visualization tools."
    )

    rb.add_h2("4.6 Input/Output Interfaces and Serialization Formats")
    rb.add_p(
        "Communication between the offline training regime and the online edge engine is formalized via dual model artifacts stored in `results/models/`: "
        "(1) `anomaly_vib_v1.npz`: A binary NumPy archive storing uncompressed parameter arrays (`center`, `precision`, `scaler_mean`, `scaler_scale`, "
        "`threshold`, `nominal_fs`, `window_samples`, `n_bands`, and `log_col_mask`); and "
        "(2) `anomaly_vib_v1.json`: Human-readable metadata recording model provenance, training bearings, threshold quantiles, feature names, and timestamps. "
        "This decoupled serialization allows edge engines written in C, C++, or Rust to load and execute identical mathematical weights."
    )

    rb.add_h2("4.7 Streaming Window Pipeline Architecture")
    rb.add_p(
        "To guarantee numerical equivalence between batch offline training and online streaming inference, the `StreamingWindower` class implements an "
        "exact FIFO buffer contract. Let $c_k$ denote the $k$-th ingested chunk. The buffer length $L_{\\text{buf}} = \\sum |c_k|$. Whenever $L_{\\text{buf}} \\ge N$, "
        "a window $W_j = \\text{concat}(\\{c_k\\})[0:N]$ is flushed, and the internal buffer drops the initial $H$ samples ($L_{\\text{buf}} \\leftarrow L_{\\text{buf}} - H$). "
        "Unit test `test_chunk_size_independence` rigorously verifies that chunk sizes of 1 sample, 1,000 samples, 1,600 samples, or prime-numbered 7,919 samples "
        "produce bitwise identical windows and anomaly scores."
    )

    rb.add_h2("4.8 Decoupled Training vs Inference Regimes")
    rb.add_p(
        "A critical design principle of this project is the total decoupling of training and inference environments. Offline training utilizes the complete "
        "scientific Python ecosystem (Scipy for MAT file loading, Scikit-learn for Ledoit-Wolf shrinkage and StandardScaler fitting, and Pandas for metadata aggregation). "
        "In stark contrast, runtime inference depends exclusively on core Python and pure NumPy. No training code, Scikit-learn dependencies, or compiler toolchains "
        "exist inside the runtime execution path. This guarantees ultra-low container footprints and eliminates runtime dependency conflicts."
    )

    rb.add_h2("4.9 Industrial PLC Integration Workflow")
    rb.add_p(
        "The edge inference engine integrates with industrial PLCs through a decoupled client-server architecture over Modbus TCP. The PLC simulator hosts "
        "a multi-threaded Modbus TCP server listening on port 5020. The edge engine streams live inference results (window index, anomaly score, health percentage, "
        "alarm state, latency) directly into the holding registers via high-speed socket writes. Simultaneously, the PLC internal 50 ms scan loop reads registers, "
        "updates diagnostic coils, evaluates stream-time persistence, and latches safety interlocks."
    )

    # =========================================================================
    # CHAPTER 5: DATASET DESCRIPTION AND DATA MANAGEMENT
    # =========================================================================
    rb.add_h1("CHAPTER 5: DATASET DESCRIPTION AND DATA MANAGEMENT")

    rb.add_h2("5.1 The Paderborn University Bearing Dataset")
    rb.add_p(
        "The empirical evaluations in this research are conducted on the benchmark Paderborn University Bearing Dataset, established in 2016 by the Chair of Design "
        "and Drive Technology (KAt) at Paderborn University, Germany. Widely recognized in international condition monitoring literature as the premier benchmark "
        "for rolling-element bearing diagnostics, the Paderborn dataset overcomes the primary limitation of earlier datasets (such as the Case Western Reserve "
        "University dataset) by providing extensive run-to-failure accelerated lifetime fatigue damage alongside artificial EDM defects under standardized "
        "industrial operating conditions."
    )

    rb.add_h2("5.2 Modular Test Rig and Acquisition Topology")
    rb.add_p(
        "The Paderborn test rig comprises a closed-loop electromechanical drivetrain consisting of: (1) A variable-speed synchronous drive motor (Type DSM5-E4.5, "
        "rated 425 V, 1.2 kW, 3,000 RPM max); (2) A torque measurement shaft (HBM T20WN, rated 20 Nm); (3) A modular test bearing module housing standard "
        "deep-groove ball bearings (Type 6205); and (4) An asynchronous load motor (Type 1LA7080-4AA10, 0.55 kW) controlled by an active load inverter. "
        "Radial test loads are dynamically applied via a pneumatic cylinder through an auxiliary bearing. The physical topology is illustrated in Figure 1.1."
    )

    rb.add_h2("5.3 Sensor Transducers and Data Channels")
    rb.add_p(
        "The test rig is instrumented with industrial-grade transducers interfaced to synchronized dSPACE data acquisition systems: "
        "(1) Piezoelectric accelerometer (Type PCB 352B), mounted radially on top of the test bearing adapter, measuring radial vibration acceleration; "
        "(2) Two Hall-effect current transducers (Type LEM HY 5-P), measuring stator phase currents $i_u$ and $i_v$ of the synchronous drive motor; "
        "(3) Piezoelectric force transducer (Kistler Type 9341B), measuring applied radial load; "
        "(4) Torque measurement flange (HBM T20WN), measuring dynamic drive shaft torque; "
        "(5) Optical incremental rotary encoder, measuring rotational speed in RPM; and "
        "(6) Thermocouples, measuring bearing housing temperature at 1 Hz."
    )

    rb.add_h2("5.4 Sampling Rate Diagnostics and Electrical Line Check")
    rb.add_p(
        "The high-rate acquisition channels (vibration and stator currents) are sampled at nominal $f_s = 64,000\\text{ Hz}$, while mechanical context channels "
        "(force, torque, speed) are sampled at $4,000\\text{ Hz}$. A critical diagnostic discovery during repository data audit revealed that the dSPACE time array "
        "in approximately 11% of raw MAT files contains irregular time step increments, causing naive timestamp differentiation to report erratic sampling rates "
        "up to ~73 kHz. However, spectral analysis of motor electrical lines in 20–500 Hz confirms that motor fundamental frequencies correspond precisely to nominal "
        "64 kHz sampling across all conditions."
    )
    rb.add_p(
        "To rigorously verify data physical validity, an exhaustive verification script (`src/inspection/line_check_all.py`) was executed across all 2,559 recordings. "
        "For each recording, the dominant spectral peak of `phase_current_1` between 20 and 500 Hz was computed via Hanning-windowed FFT under nominal 64 kHz and "
        "compared against the theoretical motor electrical frequency $f_{\\text{elec}} = 4 \\times f_{\\text{shaft}} = 4 \\times (\\text{RPM}/60)$ (for a 4-pole motor). "
        "Remarkably, **2,559 out of 2,559 recordings (100.0%)** agreed within 1.0 Hz, with zero disagreements and zero exceptions. This definitive empirical evidence "
        "proves that all high-rate channels must be processed strictly using nominal $f_s = 64,000\\text{ Hz}$."
    )

    rb.add_h2("5.5 Bearing Catalog and Damage Classification")
    rb.add_p(
        "The Paderborn dataset encompasses 32 individual 6205 deep-groove ball bearings categorized into three distinct operational groups:"
    )
    rb.add_bullet(
        "6 bearings (K001, K002, K003, K004, K005, K006). These bearings possess no damage and serve to establish baseline healthy operational envelopes.",
        bold_prefix="Healthy Baseline Group: "
    )
    rb.add_bullet(
        "12 bearings featuring artificially introduced localized damage via Electric Discharge Machining (EDM, trench widths 0.12–0.25 mm), drilling (0.9–3.0 mm holes), "
        "or manual grinding. Six outer race damage bearings (KA01, KA03, KA05, KA06, KA07, KA08, KA09) and six inner race damage bearings (KI01, KI03, KI05, KI07, KI08).",
        bold_prefix="Artificial Damage Group: "
    )
    rb.add_bullet(
        "14 bearings subjected to accelerated lifetime fatigue testing under starvation lubrication, excessive radial loads, and abrasive particles. Five outer race "
        "spalling bearings (KA04, KA15, KA16, KA22, KA30), three inner race spalling bearings (KI04, KI14, KI16, KI17, KI18, KI21), and three combined damage "
        "bearings with fatigue across inner race, outer race, and rolling elements (KB23, KB24, KB27).",
        bold_prefix="Real Fatigue Damage Group: "
    )

    rb.add_h2("5.6 Operating Conditions and Parameter Combinations")
    rb.add_p(
        "Each bearing was systematically tested across four distinct operating parameter combinations encompassing two shaft rotational speeds (900 RPM and 1,500 RPM), "
        "two load torques (0.1 Nm and 0.7 Nm), and two radial forces (400 N and 1,000 N), as detailed in Table 5.1."
    )
    cond_rows = [
        ("N09_M07_F10", "900 RPM (15.0 Hz)", "0.7 Nm (35% rated)", "1,000 N (100% rated)", "Low speed, high torque, high radial force"),
        ("N15_M01_F10", "1,500 RPM (25.0 Hz)", "0.1 Nm (5% rated)", "1,000 N (100% rated)", "High speed, low torque, high radial force"),
        ("N15_M07_F04", "1,500 RPM (25.0 Hz)", "0.7 Nm (35% rated)", "400 N (40% rated)", "High speed, high torque, low radial force"),
        ("N15_M07_F10", "1,500 RPM (25.0 Hz)", "0.7 Nm (35% rated)", "1,000 N (100% rated)", "High speed, high torque, high radial force (rated continuous)"),
    ]
    rb.add_table(["Condition Code", "Rotational Speed", "Load Torque", "Radial Force", "Operational Significance"], cond_rows, [Inches(1.5), Inches(1.5), Inches(1.5), Inches(1.5), Inches(0.27)])

    rb.add_h2("5.7 Usable Dataset Partitioning and Exclusions")
    rb.add_p(
        "Across the 32 bearings and 4 operating conditions, each condition was repeated 20 times (each recording lasting ~4.0 seconds, yielding ~256,000 samples). "
        "This produces an expected total of $32 \\times 4 \\times 20 = 2,560$ recordings. A systematic data integrity audit revealed that exactly one raw file, "
        "`N15_M01_F10_KA08_2.mat`, is corrupted at the binary MATLAB level (raising a `TypeError: Expecting matrix here` in SciPy loadmat; verified identical SHA-256 "
        "after re-extraction from original archive). This file is explicitly excluded via `configs/excluded_files.txt`, establishing an active, verified corpus of "
        "**2,559 usable recordings**."
    )

    rb.add_h2("5.8 Protocol 1 (P1): 3-Fold Grouped Cross-Validation")
    rb.add_p(
        "Protocol 1 implements a 3-fold grouped cross-validation scheme. In each fold, bearings are partitioned such that no bearing ever appears in both training "
        "and test partitions. The 6 healthy bearings are distributed evenly (3 train, 1 validation, 2 test). Artificial and real damage bearings are similarly "
        "stratified. Protocol 1 evaluates general model stability across folds under mixed artificial and real defect representation."
    )

    rb.add_h2("5.9 Protocol 2 (P2): Artificial-to-Real Generalization")
    rb.add_p(
        "Protocol 2 represents the ultimate scientific test of practical edge condition monitoring: evaluating whether an unsupervised model calibrated strictly "
        "on healthy and artificial laboratory defects can generalize to naturally propagated accelerated lifetime damage. In Protocol 2: "
        "(1) Training set: Healthy bearings K001, K002, K003 (3,600 windows) + 10 artificial damage bearings; "
        "(2) Validation set: Healthy bearing K004 (1,200 windows) + 2 artificial damage bearings (KA03, KI08); "
        "(3) Test set: Healthy test bearings K005, K006 (2,400 windows) and **ALL 14 real-damage bearings** (16,800 windows; total test = 19,200 windows). "
        "Crucially, **no real-damage bearing data exists in the training or validation sets**, eliminating any possibility of data leakage."
    )

    rb.add_h2("5.10 Data Integrity and Leakage Prevention Guarantees")
    rb.add_p(
        "Data leakage is a notorious flaw in machine learning literature, frequently caused by randomly shuffling overlapping temporal windows across splits. "
        "In this project, data leakage is prevented by mathematical construction: partitioning is enforced strictly at the **bearing ID level**. All 80 recordings "
        "belonging to a specific bearing reside entirely within a single partition. Furthermore, temporal windows are extracted non-overlappingly ($H = N = 16,000$ samples), "
        "guaranteeing zero correlation between consecutive evaluation frames across boundaries."
    )

    # =========================================================================
    # CHAPTER 6: DATA PREPROCESSING AND FEATURE ENGINEERING
    # =========================================================================
    rb.add_h1("CHAPTER 6: DATA PREPROCESSING AND FEATURE ENGINEERING")

    rb.add_h2("6.1 Preprocessing Pipeline Overview")
    rb.add_p(
        "The preprocessing and feature engineering subsystem (`src/data/preprocess.py`) transforms continuous, noisy raw vibration waveforms into a standardized, "
        "low-dimensional feature representation. The pipeline operates entirely in the digital domain, utilizing strictly pure-NumPy operations to maintain complete "
        "portability to edge devices without requiring SciPy, Pandas, or external DSP libraries."
    )

    rb.add_h2("6.2 Temporal Segmentation and Window Sizing")
    rb.add_p(
        "Raw vibration acceleration signals are framed into temporal windows of duration $T_w = 0.25\\text{ s}$. At nominal sampling rate $f_s = 64,000\\text{ Hz}$, "
        "each window contains exactly:"
    )
    rb.add_equation("N = f_s \\cdot T_w = 64,000 \\cdot 0.25 = 16,000 \\text{ discrete samples}", "6.1")
    rb.add_p(
        "The choice of $T_w = 0.25\\text{ s}$ reflects an optimal physical compromise: at the lowest motor shaft speed of 900 RPM ($f_r = 15.0\\text{ Hz}$), "
        "a 250 ms window spans $0.25 \\times 15.0 = 3.75$ complete shaft revolutions and over 13 ball impact cycles for outer race defects ($f_{\\text{BPFO}} \\approx 53.8\\text{ Hz}$). "
        "This duration provides sufficient statistical sample size for reliable moment estimation while providing a fine temporal resolution of 4 diagnostic updates per second."
    )

    rb.add_h2("6.3 Arbitrary Chunk Processing: StreamingWindower Algorithm")
    rb.add_p(
        "To interface with realistic industrial DMA buffers and network packets, the `StreamingWindower` class ingests arbitrary chunk sizes $C_k$ into an internal FIFO buffer. "
        "Let $B$ denote the internal buffer list. Upon calling `feed(chunk)`:"
    )
    rb.add_equation("B <- B U {c_k},   with L_buf = Sum(|c_i|)", "Equation 6.1")
    rb.add_p(
        "While L_buf >= N, the buffer is flattened contiguously, a complete window W = B[0:N] is appended to the ready queue, and the buffer is advanced "
        "by hop size H = 16,000 (B <- B[H:]). Incomplete residual samples remain buffered until subsequent chunks arrive. This guarantees bitwise equivalence "
        "between streaming ingestion and offline batch processing."
    )

    rb.add_h2("6.4 Feature Extraction: Time-Domain Statistical Metrics")
    rb.add_p(
        "For each 16,000-sample window x[n], five statistical time-domain features are computed to quantify signal energy, peak impulsiveness, and waveform asymmetry:"
    )
    rb.add_bullet("Quantifies average vibrational signal power: RMS = sqrt((1 / N) · Σ x[n]^2).", bold_prefix="1. Root Mean Square (RMS): ")
    rb.add_bullet("Measures maximum dynamic displacement swing: Pk-Pk = max(x[n]) - min(x[n]).", bold_prefix="2. Peak-to-Peak: ")
    rb.add_bullet("Ratio of peak amplitude to RMS power, highly sensitive to spalling impacts: Crest Factor = max(|x[n]|) / (RMS + 1e-12).", bold_prefix="3. Crest Factor: ")
    rb.add_bullet("Quantifies waveform asymmetry around the mean: Skewness = (1 / N) · Σ ((x[n] - x̄) / σ)^3.", bold_prefix="4. Skewness: ")
    rb.add_bullet("Excess kurtosis (relative to Gaussian = 0), indicating heavy-tailed impact distributions: Kurtosis = (1 / N) · Σ ((x[n] - x̄) / σ)^4 - 3.0.", bold_prefix="5. Kurtosis: ")

    rb.add_h2("6.5 Feature Extraction: Frequency Sub-Band Energies via rFFT")
    rb.add_p(
        "To capture spectral energy redistribution caused by bearing structural resonance excitations, the real-input Fast Fourier Transform (rFFT) is evaluated:"
    )
    rb.add_equation("X[k] = Σ x[n] · exp(-j · 2π · k · n / N),   for k = 0, 1, ..., N/2", "Equation 6.2")
    rb.add_p(
        "The discrete power spectrum P[k] = |X[k]|^2 is partitioned across K = 8 logarithmically spaced frequency sub-bands covering 1 Hz to fs/2 = 32,000 Hz. "
        "Sub-band energy E_b is defined as the normalized sum of squared DFT magnitudes within bin boundaries [k_low,b, k_high,b):"
    )
    rb.add_equation("E_b = (1 / N) · Σ |X[k]|^2,   for k = k_low,b to k_high,b - 1", "Equation 6.3")

    rb.add_h2("6.6 Logarithmic Frequency Edge Formulation")
    rb.add_p(
        "Logarithmic frequency spacing mimics the octave-band structure of acoustic emissions, allocating higher spectral resolution to low frequencies (where shaft speed "
        "and defect fundamentals reside) while aggregating high frequencies (where structural resonances and friction broadband noise appear). Continuous frequency "
        "edges f_b are generated via log-spacing:"
    )
    rb.add_equation("f_b = 10^(log10(f_min) + b · (log10(f_max) - log10(f_min)) / K),   for b = 0, 1, ..., 8", "Equation 6.4")
    rb.add_p(
        "with f_min = 1.0 Hz and f_max = 32,000 Hz. Discrete DFT bin indices are mapped via frequency resolution Δf = fs / N = 4.0 Hz:"
    )
    rb.add_equation("k_b = clip(round(f_b / Δf), 0, N/2)", "Equation 6.5")

    rb.add_h2("6.7 Log-Energy Dynamic Range Transformation")
    rb.add_p(
        "Spectral band energies exhibit exponential dynamic ranges spanning multiple orders of magnitude between healthy smooth running and severe spalling. "
        "To linearize dynamic range and stabilize variance for multivariate Gaussian modeling, a base-10 logarithmic transformation is applied strictly to the "
        "sub-band energy columns:"
    )
    rb.add_equation("Ẽ_b = log10(E_b + ε),   with ε = 10^(-12)", "Equation 6.6")
    rb.add_p(
        "The five time-domain features (RMS, Peak-to-Peak, Crest Factor, Skewness, Kurtosis) remain untransformed in their original linear domain."
    )

    rb.add_h2("6.8 Offline Healthy Z-Score Standardization")
    rb.add_p(
        "Features vary widely in physical units (e.g., RMS in m/s^2 vs raw kurtosis). Offline z-score standardization parameters (x̄_j, σ_j) "
        "are computed strictly across all healthy training windows:"
    )
    rb.add_equation("z_j = (x_j - x̄_j) / σ_j,   for j = 1, 2, ..., 13", "Equation 6.7")
    rb.add_p(
        "These scalar vectors (13 means and 13 standard deviations) are exported directly into anomaly_vib_v1.npz and applied element-wise at edge runtime. "
        "The complete 13-feature vector specification is summarized in Table 6.1."
    )
    feat_rows = [
        ("vibration_1__rms", "Time Domain", "Root Mean Square acceleration", "Linear (m/s^2)"),
        ("vibration_1__peak_to_peak", "Time Domain", "Peak-to-Peak dynamic displacement swing", "Linear (m/s^2)"),
        ("vibration_1__crest_factor", "Time Domain", "Peak amplitude divided by RMS power", "Dimensionless ratio"),
        ("vibration_1__skewness", "Time Domain", "Third standardized moment (waveform asymmetry)", "Dimensionless"),
        ("vibration_1__kurtosis", "Time Domain", "Fourth standardized moment minus 3 (excess impulsiveness)", "Dimensionless"),
        ("vibration_1__band_0", "Frequency Domain", "rFFT sub-band energy: 1.0 Hz – 3.2 Hz", "log10(energy)"),
        ("vibration_1__band_1", "Frequency Domain", "rFFT sub-band energy: 3.2 Hz – 10.3 Hz", "log10(energy)"),
        ("vibration_1__band_2", "Frequency Domain", "rFFT sub-band energy: 10.3 Hz – 33.1 Hz", "log10(energy)"),
        ("vibration_1__band_3", "Frequency Domain", "rFFT sub-band energy: 33.1 Hz – 106.3 Hz", "log10(energy)"),
        ("vibration_1__band_4", "Frequency Domain", "rFFT sub-band energy: 106.3 Hz – 341.2 Hz", "log10(energy)"),
        ("vibration_1__band_5", "Frequency Domain", "rFFT sub-band energy: 341.2 Hz – 1,095.3 Hz", "log10(energy)"),
        ("vibration_1__band_6", "Frequency Domain", "rFFT sub-band energy: 1,095.3 Hz – 3,516.3 Hz", "log10(energy)"),
        ("vibration_1__band_7", "Frequency Domain", "rFFT sub-band energy: 3,516.3 Hz – 32,000.0 Hz", "log10(energy)"),
    ]
    rb.add_table(["Feature Name", "Domain", "Physical Description", "Transform"], feat_rows, [Inches(2.2), Inches(1.3), Inches(2.2), Inches(0.57)])
    print("Checkpoint: Chapters 1 to 6 successfully appended.")


if __name__ == "__main__":
    rb = ReportBuilder()
    build_chapters_1_to_6(rb)
    rb.save(DOCX_OUT)
'''