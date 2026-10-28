"""Bearing role metadata and playlists for the P2 evaluation protocol.

Defines the exact role of all 32 bearings according to data/processed/metadata/splits/p2.json
and data/processed/metadata/labels.csv:
  - test: 16 bearings (healthy K005, K006; 14 real-damage bearings)
  - val:   3 bearings (healthy K004 which set the threshold; artificial KA03, KI08)
  - train: 13 bearings (healthy K001..K003 which fitted the model; 10 artificial bearings)

Role codes for PLC HR8:
  0 = test
  1 = validation
  2 = training
"""
from __future__ import annotations

ROLE_CODES = {
    "test": 0,
    "val": 1,
    "train": 2,
}

# Healthy first, then real damage
PLAYLIST_TEST = [
    "K005", "K006",
    "KA04", "KA15", "KA16", "KA22", "KA30",
    "KB23", "KB24", "KB27",
    "KI04", "KI14", "KI16", "KI17", "KI18", "KI21",
]

# Healthy first, then artificial
PLAYLIST_VAL = [
    "K004",
    "KA03", "KI08",
]

# Healthy first, then artificial
PLAYLIST_TRAIN = [
    "K001", "K002", "K003",
    "KA01", "KA05", "KA06", "KA07", "KA08", "KA09",
    "KI01", "KI03", "KI05", "KI07",
]

PLAYLIST_ALL = PLAYLIST_TEST + PLAYLIST_VAL + PLAYLIST_TRAIN

# Legacy playlists preserved for backward compatibility
PLAYLIST_LEGACY_FIVE = ["K005", "KA04", "KB23", "K006", "KA16"]
PLAYLIST_LEGACY_TEST16 = ["K005", "KA04", "KB23", "KB24", "KA16", "KI04", "K006"]

# Exact role descriptions per bearing
BEARING_ROLES: dict[str, dict[str, str | int]] = {
    "K001": {"group": "healthy",    "p2_role": "train", "role_code": 2, "role_note": "TRAINING: healthy windows fitted the model"},
    "K002": {"group": "healthy",    "p2_role": "train", "role_code": 2, "role_note": "TRAINING: healthy windows fitted the model"},
    "K003": {"group": "healthy",    "p2_role": "train", "role_code": 2, "role_note": "TRAINING: healthy windows fitted the model"},
    "K004": {"group": "healthy",    "p2_role": "val",   "role_code": 1, "role_note": "VALIDATION: healthy K004 set the threshold"},
    "K005": {"group": "healthy",    "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "K006": {"group": "healthy",    "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KA01": {"group": "artificial", "p2_role": "train", "role_code": 2, "role_note": "TRAIN role; damaged windows not used by the deployed model"},
    "KA03": {"group": "artificial", "p2_role": "val",   "role_code": 1, "role_note": "VALIDATION role; damaged windows not used by the deployed model"},
    "KA04": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KA05": {"group": "artificial", "p2_role": "train", "role_code": 2, "role_note": "TRAIN role; damaged windows not used by the deployed model"},
    "KA06": {"group": "artificial", "p2_role": "train", "role_code": 2, "role_note": "TRAIN role; damaged windows not used by the deployed model"},
    "KA07": {"group": "artificial", "p2_role": "train", "role_code": 2, "role_note": "TRAIN role; damaged windows not used by the deployed model"},
    "KA08": {"group": "artificial", "p2_role": "train", "role_code": 2, "role_note": "TRAIN role; damaged windows not used by the deployed model"},
    "KA09": {"group": "artificial", "p2_role": "train", "role_code": 2, "role_note": "TRAIN role; damaged windows not used by the deployed model"},
    "KA15": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KA16": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KA22": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KA30": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KB23": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KB24": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KB27": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KI01": {"group": "artificial", "p2_role": "train", "role_code": 2, "role_note": "TRAIN role; damaged windows not used by the deployed model"},
    "KI03": {"group": "artificial", "p2_role": "train", "role_code": 2, "role_note": "TRAIN role; damaged windows not used by the deployed model"},
    "KI04": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KI05": {"group": "artificial", "p2_role": "train", "role_code": 2, "role_note": "TRAIN role; damaged windows not used by the deployed model"},
    "KI07": {"group": "artificial", "p2_role": "train", "role_code": 2, "role_note": "TRAIN role; damaged windows not used by the deployed model"},
    "KI08": {"group": "artificial", "p2_role": "val",   "role_code": 1, "role_note": "VALIDATION role; damaged windows not used by the deployed model"},
    "KI14": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KI16": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KI17": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KI18": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
    "KI21": {"group": "real",       "p2_role": "test",  "role_code": 0, "role_note": "TEST: never used in fitting"},
}


def get_bearing_info(bearing: str) -> dict[str, str | int]:
    """Return dictionary with group, p2_role, role_code, and role_note."""
    return BEARING_ROLES.get(bearing, {
        "group": "unknown",
        "p2_role": "unknown",
        "role_code": 0,
        "role_note": "",
    })

