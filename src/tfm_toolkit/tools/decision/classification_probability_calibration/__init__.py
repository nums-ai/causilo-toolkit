"""Train-only calibration of saved, explicitly class-aligned probabilities."""
from .calibration import ProbabilityCalibrator, CalibratedPredictor

__all__ = ["ProbabilityCalibrator", "CalibratedPredictor"]
