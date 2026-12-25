"""Animal species database and configuration loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
DEFAULT_CLASSES_PATH = PROJECT_ROOT / "config" / "animal_classes.yaml"


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file safely, returning an empty dict if missing."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def load_app_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the main application configuration."""
    return load_yaml(config_path or DEFAULT_CONFIG_PATH)


@dataclass(frozen=True)
class AnimalInfo:
    """Metadata describing an animal species."""

    species: str
    diet: str
    scientific_name: str = "Unknown"
    danger_level: str = "low"
    description: str = ""

    @property
    def is_carnivore(self) -> bool:
        return self.diet.lower() == "carnivore"


class AnimalDatabase:
    """Lookup service for animal species, aliases, and dietary classification."""

    def __init__(self, classes_path: Optional[Path] = None) -> None:
        raw = load_yaml(classes_path or DEFAULT_CLASSES_PATH)
        self._species: Dict[str, AnimalInfo] = {}
        self._aliases: Dict[str, str] = {}

        for name, meta in (raw.get("species") or {}).items():
            key = str(name).strip().lower()
            meta = meta or {}
            self._species[key] = AnimalInfo(
                species=key,
                diet=str(meta.get("diet", "unknown")).strip().lower(),
                scientific_name=str(meta.get("scientific_name", "Unknown")),
                danger_level=str(meta.get("danger_level", "low")).strip().lower(),
                description=str(meta.get("description", "")),
            )

        for alias, target in (raw.get("aliases") or {}).items():
            self._aliases[str(alias).strip().lower()] = str(target).strip().lower()

    def normalize_label(self, label: str) -> str:
        """Normalize a raw model class label and resolve known aliases."""
        cleaned = str(label).strip().lower().replace("_", " ")
        return self._aliases.get(cleaned, cleaned)

    def is_known_animal(self, label: str) -> bool:
        """Return True if the label corresponds to a known animal species."""
        return self.normalize_label(label) in self._species

    def get_info(self, label: str) -> AnimalInfo:
        """Return AnimalInfo for a label, falling back to an unknown entry."""
        canonical = self.normalize_label(label)
        if canonical in self._species:
            return self._species[canonical]
        return AnimalInfo(species=canonical, diet="unknown")

    def is_carnivore(self, label: str) -> bool:
        """Return True if the given species label is classified as a carnivore."""
        return self.get_info(label).is_carnivore

    def list_species(self, diet: Optional[str] = None) -> list[str]:
        """List all registered species, optionally filtered by diet."""
        if diet is None:
            return sorted(self._species.keys())
        target = diet.strip().lower()
        return sorted(k for k, v in self._species.items() if v.diet == target)
