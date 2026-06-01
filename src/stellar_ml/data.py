"""Dataset generation and loading utilities for the Stellar Classification Lab.

The repository uses a synthetic but astronomy-inspired catalog so the project is
fully reproducible and does not depend on external downloads or data licenses.
The goal is ML workflow practice, not scientific catalog publication.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "stellar_catalog.csv"

SPECTRAL_CLASSES = ["O", "B", "A", "F", "G", "K", "M"]


@dataclass(frozen=True)
class ClassProfile:
    """Physical ranges used to generate one spectral class."""

    temperature_range: tuple[float, float]
    bv_range: tuple[float, float]
    log_luminosity_range: tuple[float, float]
    mass_range: tuple[float, float]


CLASS_PROFILES: dict[str, ClassProfile] = {
    "O": ClassProfile((30000, 45000), (-0.35, -0.20), (4.8, 6.1), (16, 60)),
    "B": ClassProfile((10000, 30000), (-0.20, 0.00), (2.0, 4.7), (2.1, 16)),
    "A": ClassProfile((7500, 10000), (0.00, 0.30), (0.7, 1.8), (1.4, 2.1)),
    "F": ClassProfile((6000, 7500), (0.30, 0.58), (0.2, 0.7), (1.04, 1.4)),
    "G": ClassProfile((5200, 6000), (0.58, 0.81), (-0.15, 0.25), (0.8, 1.04)),
    "K": ClassProfile((3700, 5200), (0.81, 1.40), (-0.7, -0.15), (0.45, 0.8)),
    "M": ClassProfile((2400, 3700), (1.40, 2.05), (-3.0, -0.7), (0.08, 0.45)),
}

FEATURE_COLUMNS = [
    "temperature_k",
    "luminosity_solar",
    "radius_solar",
    "absolute_magnitude",
    "color_index_bv",
    "mass_solar",
    "metallicity_feh",
]

CLASSIFICATION_TARGET = "spectral_class"
REGRESSION_TARGET = "absolute_magnitude"


def _sample_for_class(label: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    profile = CLASS_PROFILES[label]

    temperature = rng.uniform(*profile.temperature_range, size=n)
    color_index = rng.uniform(*profile.bv_range, size=n)
    log_luminosity = rng.uniform(*profile.log_luminosity_range, size=n)
    luminosity = np.power(10, log_luminosity)
    mass = rng.uniform(*profile.mass_range, size=n)

    # Stefan-Boltzmann relationship in solar units:
    # R/R_sun = sqrt(L/L_sun) / (T/T_sun)^2
    radius = np.sqrt(luminosity) / np.power(temperature / 5778.0, 2)
    absolute_magnitude = 4.83 - 2.5 * np.log10(luminosity)

    # Small measurement noise makes the task less toy-like while keeping the
    # relationship understandable.
    temperature = temperature + rng.normal(0, temperature * 0.015)
    color_index = color_index + rng.normal(0, 0.025, size=n)
    radius = radius * rng.lognormal(mean=0, sigma=0.05, size=n)
    absolute_magnitude = absolute_magnitude + rng.normal(0, 0.12, size=n)
    metallicity = rng.normal(-0.05, 0.28, size=n).clip(-1.2, 0.6)

    return pd.DataFrame(
        {
            "temperature_k": temperature.round(2),
            "luminosity_solar": luminosity.round(5),
            "radius_solar": radius.round(5),
            "absolute_magnitude": absolute_magnitude.round(4),
            "color_index_bv": color_index.round(4),
            "mass_solar": mass.round(4),
            "metallicity_feh": metallicity.round(4),
            "spectral_class": label,
        }
    )


def generate_stellar_catalog(
    n_samples: int = 1400,
    random_state: int = 42,
    class_labels: Iterable[str] = SPECTRAL_CLASSES,
) -> pd.DataFrame:
    """Generate a reproducible synthetic stellar catalog.

    Parameters
    ----------
    n_samples:
        Total number of rows to generate.
    random_state:
        Random seed for reproducibility.
    class_labels:
        Spectral classes to include.
    """

    labels = list(class_labels)
    if not labels:
        raise ValueError("At least one spectral class is required.")
    if n_samples < len(labels):
        raise ValueError("n_samples must be at least the number of classes.")

    rng = np.random.default_rng(random_state)
    base_count = n_samples // len(labels)
    remainder = n_samples % len(labels)

    frames = []
    for idx, label in enumerate(labels):
        if label not in CLASS_PROFILES:
            raise ValueError(f"Unknown spectral class: {label}")
        count = base_count + (1 if idx < remainder else 0)
        frames.append(_sample_for_class(label, count, rng))

    catalog = pd.concat(frames, ignore_index=True)
    catalog = catalog.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    catalog.insert(0, "star_id", [f"STAR-{i:05d}" for i in range(1, len(catalog) + 1)])
    return catalog


def save_default_catalog(path: Path = DEFAULT_DATA_PATH, n_samples: int = 1400) -> Path:
    """Create and save the default catalog used by the experiments."""

    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_stellar_catalog(n_samples=n_samples)
    df.to_csv(path, index=False)
    return path


def load_catalog(path: str | Path = DEFAULT_DATA_PATH, auto_create: bool = True) -> pd.DataFrame:
    """Load the stellar catalog, optionally generating it if it is missing."""

    path = Path(path)
    if not path.exists():
        if not auto_create:
            raise FileNotFoundError(path)
        save_default_catalog(path=path)
    return pd.read_csv(path)


def split_features_targets(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return feature matrix, classification target, and regression target."""

    missing = [col for col in FEATURE_COLUMNS + [CLASSIFICATION_TARGET] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    X = df[FEATURE_COLUMNS].copy()
    y_class = df[CLASSIFICATION_TARGET].copy()
    y_reg = df[REGRESSION_TARGET].copy()
    return X, y_class, y_reg
