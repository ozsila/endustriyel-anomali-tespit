"""Kaydedilmiş modelle, eğitim yapmadan tahmin üretir.

Örnek:
  python predict.py --csv factory_dataset.csv --out tahminler.csv
  python predict.py --json '{"Temperature": 50, "Vibration": 0.8, "Pressure": 3.5, "Motor_RPM": 1400, "Current": 10, "Working_Hours": 12}'
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import joblib
import keras
import numpy as np
import pandas as pd

from common import FEATURES, NORMAL_RANGES, SensorInputError, reconstruction_error, validate_record

HERE = Path(__file__).resolve().parent
def out_of_range(values):
    """Normal aralığın dışındaki sensörlerin adlarını döndürür."""
    names = []
    for name, value in zip(FEATURES, values):
        low, high = NORMAL_RANGES[name]
        if value < low or value > high:
            names.append(name)
    return names

class AnomalyDetector:
    def __init__(self, folder=HERE):
        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.scaler = joblib.load(folder / "scaler.joblib")
        self.model = keras.models.load_model(folder / "anomaly_model.keras")
        self.threshold = self.config["threshold"]

    def predict(self, records):
        """Her kayıt için sonuç döndürür; geçersiz kayıt diğerlerini durdurmaz."""
        results, valid, rows = [], [], []
        for i, record in enumerate(records):
            try:
                rows.append(validate_record(record))
                valid.append(i)
                results.append(None)
            except SensorInputError as exc:
                results.append({"status": "hata", "message": str(exc)})
        if rows:
            errors = reconstruction_error(self.model,
        self.scaler.transform(np.array(rows)))
            for i, e, values in zip(valid, errors, rows):
                results[i] = {"status": "anomali" if e > self.threshold else "normal", "error": float(e),
                              "warning": out_of_range(values)}
        return results


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Endüstriyel anomali tahmini")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", help="Sensör sütunlarını içeren CSV")
    source.add_argument("--json", help="Tek kayıt (JSON nesnesi)")
    parser.add_argument("--out", help="CSV sonuç dosyası")
    args = parser.parse_args()
    if args.json:
        try:
            records = [json.loads(args.json)]
        except json.JSONDecodeError as exc:
            parser.error(f"Geçersiz JSON: {exc}")
        if not isinstance(records[0], dict):
            parser.error("JSON bir nesne olmalıdır")
    else:
        records = pd.read_csv(args.csv).to_dict("records")
    results = AnomalyDetector().predict(records)
    if args.out:
        pd.DataFrame(results).to_csv(args.out, index=False)
    if args.json:
        print(json.dumps(results[0], ensure_ascii=False))
    else:
        print(pd.Series([r["status"] for r in results]).value_counts().to_string())


if __name__ == "__main__":
    main()
