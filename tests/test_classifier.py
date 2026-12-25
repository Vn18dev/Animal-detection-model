"""Unit tests for AnimalDatabase, AnimalClassifier, and CarnivoreDetector."""

import unittest

from detection.animal_classifier import AnimalClassifier
from detection.carnivore_detector import CarnivoreDetector
from utils.animal_database import AnimalDatabase
from utils.notifications import format_carnivore_message


class TestClassifierAndDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self.db = AnimalDatabase()
        self.classifier = AnimalClassifier(database=self.db, filter_non_animals=True)
        self.carnivore_detector = CarnivoreDetector()

    def test_carnivore_and_herbivore_classification(self) -> None:
        lion = self.classifier.classify("lion", 0.92, (10, 20, 100, 120))
        zebra = self.classifier.classify("zebra", 0.88, (130, 40, 220, 160))
        car = self.classifier.classify("car", 0.95, (0, 0, 50, 50))

        self.assertIsNotNone(lion)
        self.assertTrue(lion.is_carnivore)
        self.assertEqual(lion.diet, "carnivore")

        self.assertIsNotNone(zebra)
        self.assertFalse(zebra.is_carnivore)
        self.assertEqual(zebra.diet, "herbivore")

        self.assertIsNone(car)

    def test_alias_resolution(self) -> None:
        grizzly = self.classifier.classify("grizzly", 0.85, (0, 0, 50, 50))
        self.assertIsNotNone(grizzly)
        self.assertEqual(grizzly.species, "bear")
        self.assertTrue(grizzly.is_carnivore)

    def test_carnivore_summary_and_message(self) -> None:
        detections = self.classifier.classify_batch(
            [
                {"label": "lion", "confidence": 0.91, "bbox": (10, 10, 80, 80)},
                {"label": "tiger", "confidence": 0.89, "bbox": (90, 10, 160, 80)},
                {"label": "elephant", "confidence": 0.94, "bbox": (170, 10, 260, 90)},
            ]
        )
        summary = self.carnivore_detector.analyze(detections)
        self.assertEqual(summary.total_animals, 3)
        self.assertEqual(summary.carnivore_count, 2)
        self.assertEqual(summary.non_carnivore_count, 1)
        self.assertTrue(summary.has_carnivores)

        msg = format_carnivore_message(
            summary.carnivore_count, summary.carnivore_species, mode="image"
        )
        self.assertIn("2 carnivorous animals detected", msg)
        self.assertIn("Lion", msg)
        self.assertIn("Tiger", msg)


if __name__ == "__main__":
    unittest.main()
