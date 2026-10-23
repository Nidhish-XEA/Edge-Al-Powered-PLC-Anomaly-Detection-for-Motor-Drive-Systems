# Experiment Protocol

> Document for the research paper: *Edge AI-Powered PLC Anomaly Detection for Motor Drive Systems*.
> Describes the two split protocols implemented in `src/data/make_splits.py`.

---

## Design Rationale: Bearing-Grouped Splits

**Core rule**: a bearing's recordings are never split across train/val/test.
This prevents the most common form of evaluation leakage in bearing datasets:
because consecutive recordings of the same bearing share highly correlated noise
(fixture, lubrication film, wear state), splitting at the *recording* level would
give artificially optimistic results.

All splits are therefore over **bearings**, not individual recordings.

---

## Protocol P1 – Grouped Cross-Validation

### Definition

| Parameter | Value |
|-----------|-------|
| Folds | 3 |
| Stratification | by group (healthy / artificial / real) |
| Random seed | 42 (fixed, deterministic) |
| Test per fold | 2 healthy + proportional artificial and real |
| Val per fold | ≥ 1 healthy + proportional artificial and real |

### Bearing distribution (32 total)

| Group | Bearings | Test per fold | Val per fold (approx) | Train per fold (approx) |
|-------|----------|---------------|----------------------|------------------------|
| healthy | 6 | 2 | 1 | 3 |
| artificial | 12 | 4 | 2 | 6 |
| real | 14 | 4–5 | 2–3 | 7–8 |

### Known limitations

1. **Small healthy set (6 bearings)**: with only 2 healthy bearings in each test fold,
   per-class accuracy estimates for the healthy class carry high variance.
   Report metric variance across all 3 folds; do not quote a single-fold number.

2. **Artificial ≠ real damage**: artificial damage was created by drilling or EDM;
   real damage developed under operating conditions. A model trained on all three
   groups may be biased toward recognising artificial patterns.
   Do not claim that P1 performance on artificial damage predicts performance on
   real-world faults.

3. **No claim of real-world generalisation**: this dataset contains only
   6203 ball bearings run at specific Paderborn rig conditions.
   Results are not generalisable to other bearing types, machines, or operating
   environments without further validation.

---

## Protocol P2 – Artificial-to-Real Transfer

### Definition

| Part | Bearings |
|------|---------|
| Train | K001, K002, K003 (healthy) + all artificial bearings except 2 |
| Val | K004 (healthy) + 1 KA* + 1 KI* artificial (selected by seed) |
| Test | K005, K006 (healthy) + **ALL 14 real-damage bearings** |

The 2 artificial bearings in val are chosen by `random.Random(seed)` with the
fixed seed to ensure reproducibility.

### Purpose

P2 tests whether a model trained **only on artificially damaged bearings**
can generalise to **real damage**. This is the most practically important
question for deployment, because real damage is expensive to collect and may
not be available for all fault types.

### Known limitations

1. **Real bearings are test-only**: any model that achieves high performance on
   the P2 test set has never "seen" real damage during training. This is
   intentional (it tests zero-shot transfer), but it also means the test set
   distribution is not represented in training.
   This makes the problem **harder** than P1.

2. **Artificial damage is not equivalent to real damage**: the damage mechanisms
   differ (drilling/EDM vs fatigue, pitting, plastic deformation).
   High P2 test performance would be a meaningful result; low performance is also
   informative.

3. **Only 6 healthy bearings**: the val set contains only 1 healthy bearing (K004).
   Healthy-class validation metrics are based on a single bearing's 80 recordings.

4. **No claim of real-world generalisation**: identical caveat as P1.

---

## File locations

| File | Description |
|------|-------------|
| `data/processed/metadata/splits/p1_fold0.json` | P1 fold 0 |
| `data/processed/metadata/splits/p1_fold1.json` | P1 fold 1 |
| `data/processed/metadata/splits/p1_fold2.json` | P1 fold 2 |
| `data/processed/metadata/splits/p2.json` | P2 artificial-to-real |

Each JSON contains `train`, `val`, `test` objects with keys:
`bearings`, `n_bearings`, `n_recordings`, `files`.

---

## Reproducibility

All splits are deterministic given the same `random_seed` (default `42`) from
`configs/data.yaml`. To regenerate:

```bash
python src/data/make_splits.py
```

The excluded file `N15_M01_F10_KA08_2.mat` does not appear in any split.
