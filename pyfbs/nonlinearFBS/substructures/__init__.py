"""Substructures: what the uncoupled parts are (FRF providers) and how they are loaded
(excitation on their input DoFs)."""

from .providers import (
    FRFProvider,
    AmplitudeFRFProvider,
    NumericalFRF,
    ExperimentalFRF,
    ExperimentalAmplitudeFRF,
)
from .excitation import Excitation, HarmonicForce, ForceTimeSeries
from .substructures import Substructures
from .craig_bampton import CraigBampton, ReducedModel

__all__ = [
    "FRFProvider", "AmplitudeFRFProvider", "NumericalFRF", "ExperimentalFRF",
    "ExperimentalAmplitudeFRF", "Excitation", "HarmonicForce", "ForceTimeSeries",
    "Substructures",
    "CraigBampton", "ReducedModel",
]
