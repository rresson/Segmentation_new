"""Project model and its sole decoder."""
from .pp_liteseg import PPLiteSegHead
from .segmentor import Segmentor, build_model

__all__ = ["PPLiteSegHead", "Segmentor", "build_model"]
