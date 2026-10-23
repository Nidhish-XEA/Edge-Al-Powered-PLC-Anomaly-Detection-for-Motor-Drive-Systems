# Healthy Bearing Variability Diagnostic

> This document factually tabulates the leave-one-healthy-bearing-out Mahalanobis distances,
> feature deviations for bearing K002 vs other healthy bearings, and documentation differences
> found in the official Paderborn measuring logs. No model tuning or threshold modification is performed.

## 1. Summary

In a leave-one-healthy-out evaluation using Ledoit-Wolf Mahalanobis distance fitted on the other five healthy bearings, bearing K002 exhibits substantially higher median distance than all other healthy bearings across both vibration-only (7.17 vs 3.15–4.97) and current-only features (12.17 vs 6.19–8.72).
The five individual features deviating most between K002 and the other healthy bearings span high-frequency current harmonics and high-frequency vibration bands, with median shifts between 1.29 and 2.12 pooled standard deviations.
Examination of the original test bench measuring logs reveals factual test setup differences: K002 was tested six months earlier than the other five bearings (March 25, 2015 vs September–October 2015) by a different operator (Stefan Brocke vs Waldemar Dück) and with different preheating duration (65 min vs 0–120 min).

## 2. Leave-One-Healthy-Bearing-Out Median Mahalanobis Distances

### Vibration-Only Features (`vibration_1__*`)

| Held-Out Bearing | Overall (All Conditions) | N09_M07_F10 | N15_M01_F10 | N15_M07_F04 | N15_M07_F10 |
|:---|---:|---:|---:|---:|---:|
| K001 | 3.41 | 3.31 | 3.52 | 3.31 | 3.44 |
| K002 | 7.17 | 16.67 | 6.77 | 6.92 | 6.84 |
| K003 | 3.16 | 3.46 | 2.99 | 3.25 | 3.01 |
| K004 | 4.30 | 5.70 | 3.78 | 4.51 | 3.93 |
| K005 | 4.97 | 4.13 | 5.40 | 3.79 | 5.77 |
| K006 | 3.15 | 3.31 | 3.10 | 3.13 | 3.09 |

### Current-Only Features (`phase_current_*`)

| Held-Out Bearing | Overall (All Conditions) | N09_M07_F10 | N15_M01_F10 | N15_M07_F04 | N15_M07_F10 |
|:---|---:|---:|---:|---:|---:|
| K001 | 6.19 | 5.90 | 6.97 | 6.22 | 5.54 |
| K002 | 12.17 | 11.67 | 12.76 | 12.11 | 12.28 |
| K003 | 8.72 | 8.05 | 9.97 | 9.22 | 7.67 |
| K004 | 7.20 | 6.52 | 7.95 | 7.17 | 7.35 |
| K005 | 6.60 | 6.47 | 7.97 | 6.15 | 6.34 |
| K006 | 7.03 | 6.30 | 10.86 | 7.04 | 6.38 |

## 3. Top 5 Feature Deviations: K002 vs Other Five Healthy Bearings

| Rank | Feature | Deviation (Pooled $\sigma$) | K002 Median | Other 5 Median | Pooled Healthy $\sigma$ |
|---:|:---|---:|---:|---:|---:|
| 1 | `phase_current_2__band_6` | 2.12 | 4.2738 | 2.1916 | 0.9828 |
| 2 | `phase_current_2__band_7` | 1.65 | 33.3330 | 28.7626 | 2.7629 |
| 3 | `vibration_1__band_7` | 1.48 | 165.7750 | 636.1293 | 317.0753 |
| 4 | `phase_current_2__band_5` | 1.40 | 1.3713 | 0.6592 | 0.5075 |
| 5 | `vibration_1__band_4` | 1.29 | 3.9822 | 12.7250 | 6.7848 |

## 4. Measuring Log Differences Across Healthy Bearings

| Bearing | Test Date | Operator | Designation | Preheating Duration | Preheating Temp | Remarks |
|:---|:---|:---|:---|:---|:---|:---|
| K001 | 17.09.2015 | Waldemar Dück | - | 37 min | 45°C | name: Waldemar Dück |
| K002 | 25.03.2015 | Stefan Brocke | 10-03 | 65 min | 50.5°C | name: Stefan Brocke |
| K003 | 17.09.2015 | Waldemar Dück | - | 37 min | 45°C | name: Waldemar Dück |
| K004 | 16.10.2015 | Waldemar Dück | - | 0 min | 54°C | nach der Einlaufzeit (5std. bei 3000N und 3000 1/min) wurde die Messung durchgeführt |
| K005 | 14.10.2015 | Waldemar Dück | - | 0 min | 54°C | nach der Einlaufzeit (10std. bei 3000N und 3000 1/min) wurde die Messung durchgeführt |
| K006 | 07.10.2015 | Waldemar Dück | 18-03 | 120 min | 46°C | name: Waldemar Dück |
