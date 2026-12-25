"""Carnivore filtering and summary statistics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List

from detection.animal_classifier import Detection


@dataclass
class CarnivoreSummary:
    """Aggregated statistics for carnivorous animals in a frame or media."""

    total_animals: int = 0
    carnivore_count: int = 0
    non_carnivore_count: int = 0
    carnivore_species: List[str] = field(default_factory=list)
    species_counts: Dict[str, int] = field(default_factory=dict)
    carnivore_detections: List[Detection] = field(default_factory=list)

    @property
    def has_carnivores(self) -> bool:
        return self.carnivore_count > 0


class CarnivoreDetector:
    """Analyzes detections to isolate and count carnivorous animals."""

    def analyze(self, detections: List[Detection]) -> CarnivoreSummary:
        carnivores = [d for d in detections if d.is_carnivore]
        all_species_counts = dict(Counter(d.species for d in detections))
        carnivore_species = [d.species for d in carnivores]

        return CarnivoreSummary(
            total_animals=len(detections),
            carnivore_count=len(carnivores),
            non_carnivore_count=len(detections) - len(carnivores),
            carnivore_species=carnivore_species,
            species_counts=all_species_counts,
            carnivore_detections=carnivores,
        )
