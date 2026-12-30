"""Eğitim ve tahmin tarafından paylaşılan sabitler, girdi doğrulama ve hata hesabı."""
import math
import numbers

import numpy as np

SEED = 42
FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]
EXCLUDED = ["Record_ID", "Machine_ID", "Is_Anomaly", "Maintenance_Note", "Archived_Task"]
NORMAL_RANGES = {
    "Temperature": (35, 65), "Vibration": (0.1, 1.5), "Pressure": (2, 5),
    "Motor_RPM": (1000, 1800), "Current": (5, 15), "Working_Hours": (1, 24),
}


class SensorInputError(ValueError):
    """Geçersiz sensör girdisi için kontrollü hata."""


def validate_record(record):
    """Kaydı doğrular ve özellikleri sabit sırada float listesi olarak döndürür.

    Yalnızca FEATURES okunur; bakım/arşiv metinleri dahil diğer alanlar yok sayılır.
    """
    values = []
    for name in FEATURES:
        raw = record.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raise SensorInputError(f"Eksik sensör bilgisi: {name}")
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (str, numbers.Real)):
            raise SensorInputError(f"{name} sayısal olmalıdır, alınan değer: {raw!r}")
        try:
            value = float(raw)
        except ValueError:
            raise SensorInputError(f"{name} sayısal olmalıdır, alınan değer: {raw!r}") from None
        if math.isnan(value):
            raise SensorInputError(f"Eksik sensör bilgisi: {name}")
        if math.isinf(value):
            raise SensorInputError(f"{name} sonlu bir sayı olmalıdır")
        if value < 0:
            raise SensorInputError(f"{name} negatif olamaz, alınan değer: {value:g}")
        values.append(value)
    if not any(values):
        raise SensorInputError("Tüm sensör değerleri sıfır: sensör bağlantısını kontrol ediniz")
    return values


def reconstruction_error(model, x_scaled):
    """Ölçeklenmiş özellikler üzerinden kayıt başına ortalama kare hata (tüm modeller için ortak)."""
    x_scaled = np.asarray(x_scaled, dtype="float32")
    pred = model.predict(x_scaled, verbose=0)
    return np.mean(np.square(x_scaled - pred), axis=1)
