"""Colonna a tendini controllata da CPG: modello MuJoCo, CPG di Hopf e simulatore."""
from .cpg import HopfChain
from .sim import GaitParams, SpineSim
from .spine_model import SpineParams, build_xml

__all__ = ["HopfChain", "GaitParams", "SpineSim", "SpineParams", "build_xml"]
