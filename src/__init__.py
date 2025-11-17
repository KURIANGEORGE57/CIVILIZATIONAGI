"""
CIVILIZATIONAGI: The Ultimate Emergent Consensus System
========================================================

A multi-agent neural communication system that models how distinct entities
can agree on the meaning of abstract reality through trial, error, and voting.

Components:
- models: Neural network architectures (Sender, Receiver, Mediator)
- environment: GridworldEnv coordinator and semantic vocabulary
- training: Master Algorithm training loop
- narrative: GPT-2 Interface Layer for human-readable narratives
- server: FastAPI server with REST endpoints
- dashboard: Real-time visualization (The God View)

Author: KURIANGEORGE57
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "KURIANGEORGE57"

from src.models import Sender, Receiver, Mediator, MediatorConsensus
from src.environment import GridworldEnv, VOCAB, REVERSE_VOCAB, SEMANTIC_CLUSTERS
from src.training import CivilizationTrainer
from src.narrative import NarrativeGenerator
from src.dashboard import CivilizationDashboard, save_dashboard

__all__ = [
    # Models
    "Sender",
    "Receiver",
    "Mediator",
    "MediatorConsensus",
    # Environment
    "GridworldEnv",
    "VOCAB",
    "REVERSE_VOCAB",
    "SEMANTIC_CLUSTERS",
    # Training
    "CivilizationTrainer",
    # Narrative
    "NarrativeGenerator",
    # Dashboard
    "CivilizationDashboard",
    "save_dashboard",
]
