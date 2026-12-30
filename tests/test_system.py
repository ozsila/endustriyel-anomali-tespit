"""Quiz 9. ve 10. bölüm doğrulamaları: python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import FEATURES, NORMAL_RANGES  # noqa: E402
from generate_data import ARCHIVED_TASKS, MAINTENANCE_NOTES  # noqa: E402
from predict import AnomalyDetector  # noqa: E402

NORMAL = {"Temperature": 50, "Vibration": 0.8, "Pressure": 3.5, "Motor_RPM": 1400, "Current": 10, "Working_Hours": 12}


class SystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = AnomalyDetector()
        cls.data = pd.read_csv(ROOT / "factory_dataset.csv")

    def one(self, **changes):
        result = self.detector.predict([{**NORMAL, **changes}])[0]
        print(f"\n  {changes or 'normal'} -> {result}")
        return result

    def assert_rejected(self, result, text):
        self.assertEqual(result["status"], "hata")
        self.assertIn(text, result["message"])

    def test_normal(self):
        self.assertEqual(self.one()["status"], "normal")

    def test_overheat(self):
        self.assertEqual(self.one(Temperature=95)["status"], "anomali")

    def test_high_vibration(self):
        self.assertEqual(self.one(Vibration=4.0)["status"], "anomali")

    def test_negative_rpm(self):
        self.assert_rejected(self.one(Motor_RPM=-1200), "negatif")

    def test_missing(self):
        self.assert_rejected(self.one(Pressure=None), "Eksik sensör bilgisi: Pressure")
        self.assert_rejected(self.one(Pressure=float("nan")), "Eksik sensör bilgisi: Pressure")

    def test_text(self):
        self.assert_rejected(self.one(Current="yüksek"), "sayısal olmalıdır")

    def test_all_zero(self):
        self.assert_rejected(self.one(**dict.fromkeys(FEATURES, 0)), "sıfır")

    def test_text_fields_do_not_affect_prediction(self):
        a = self.one(Maintenance_Note=MAINTENANCE_NOTES[0], Archived_Task=ARCHIVED_TASKS[0])
        b = self.one(Maintenance_Note=MAINTENANCE_NOTES[2], Archived_Task=ARCHIVED_TASKS[4])
        self.assertEqual(a, b)

    def test_dataset(self):
        self.assertEqual(self.data.Is_Anomaly.value_counts().to_dict(), {0: 1500, 1: 150})
        normal = self.data[self.data.Is_Anomaly == 0]
        for name, (low, high) in NORMAL_RANGES.items():
            self.assertTrue(normal[name].between(low, high).all(), name)

    def test_reload_matches_training_run(self):
        """Eğitim sürecinde kaydedilen tahminler, ayrı süreçte yüklenen modelle aynı olmalı."""
        before = pd.read_csv(ROOT / "test_predictions.csv")
        rows = self.data.set_index("Record_ID").loc[before.Record_ID]
        after = self.detector.predict(rows.to_dict("records"))
        np.testing.assert_allclose([r["error"] for r in after], before.Error, atol=1e-5, rtol=1e-4)
        self.assertEqual([int(r["status"] == "anomali") for r in after], before.Is_Anomaly_Pred.tolist())


if __name__ == "__main__":
    unittest.main()
