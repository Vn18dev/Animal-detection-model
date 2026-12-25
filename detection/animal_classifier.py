"""Species classification and animal filtering for raw model detections."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

from utils.animal_database import AnimalDatabase


@dataclass
class Detection:
    """Single detected animal instance in a frame."""

    species: str
    raw_label: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    diet: str
    is_carnivore: bool
    danger_level: str = "low"
    scientific_name: str = "Unknown"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AnimalClassifier:
    """Classifies raw detection labels into animal species and dietary groups."""

    def __init__(
        self,
        database: Optional[AnimalDatabase] = None,
        filter_non_animals: bool = True,
    ) -> None:
        self.db = database or AnimalDatabase()
        self.filter_non_animals = filter_non_animals

    def classify(
        self,
        raw_label: str,
        confidence: float,
        bbox: Tuple[float, float, float, float],
    ) -> Optional[Detection]:
        """Convert a raw detection into a structured Detection or None if filtered."""
        if self.filter_non_animals and not self.db.is_known_animal(raw_label):
            return None

        info = self.db.get_info(raw_label)
        return Detection(
            species=info.species,
            raw_label=str(raw_label),
            confidence=float(confidence),
            bbox=tuple(float(v) for v in bbox),  # type: ignore[arg-type]
            diet=info.diet,
            is_carnivore=info.is_carnivore,
            danger_level=info.danger_level,
            scientific_name=info.scientific_name,
        )

    def classify_batch(
        self,
        raw_detections: List[Dict[str, Any]],
    ) -> List[Detection]:
        """Classify a list of raw detection dicts ({label, confidence, bbox})."""
        results: List[Detection] = []
        for item in raw_detections:
            det = self.classify(
                raw_label=item["label"],
                confidence=item["confidence"],
                bbox=item["bbox"],
            )
            if det is not None:
                results.append(det)
        return results
