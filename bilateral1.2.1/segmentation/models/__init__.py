"""Project model and its sole decoder."""
from .bilateral_pfb import BilateralPFBHead
from .segmentor import Segmentor, build_model

__all__ = ["BilateralPFBHead", "Segmentor", "build_model"]
