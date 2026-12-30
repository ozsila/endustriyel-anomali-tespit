"""Üç kayıp fonksiyonunu karşılaştırır, en iyi modeli kaydeder ve yeniden yüklemeyi doğrular."""
import json
import math
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import joblib
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import EXCLUDED, FEATURES, SEED, reconstruction_error

EPOCHS, BATCH, LR, HUBER_DELTA, PERCENTILE = 20, 32, 0.001, 1.0, 95
LAYERS = [64, 32, 16, 3, 16, 32, 64]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, RED = "#257de0", "#ec4647"


def build_model():
    n = len(FEATURES)
    x = inputs = keras.Input((n,), name="input")
    for i, units in enumerate(LAYERS):
        bottleneck = units == 3
        x = keras.layers.Dense(units, activation="linear" if bottleneck else "relu",
                               name="bottleneck" if bottleneck else f"dense_{i}_{units}")(x)
    return keras.Model(inputs, keras.layers.Dense(n, activation="linear", name="output")(x))


def manual_param_count():
    sizes = [len(FEATURES), *LAYERS, len(FEATURES)]
    return sum(a * b + b for a, b in zip(sizes, sizes[1:]))


def compile_model(model, loss):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR), loss=loss)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def plot_losses(histories):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, (name, h) in zip(axes, histories.items()):
        style(ax)
        ax.grid(axis="y", color=GRID, lw=.8)
        ep = range(1, EPOCHS + 1)
        ax.plot(ep, h["loss"], color=BLUE, lw=2, label="Eğitim")
        ax.plot(ep, h["val_loss"], color=RED, lw=2, ls="--", label="Doğrulama")
        ax.set_title(name, color=INK, loc="left")
        ax.set_xlabel("Epoch", color=MUTED)
        ax.set_ylim(0)
        ax.set_xticks([1, 5, 10, 15, 20])
    axes[0].set_ylabel("Modelin kendi kaybı", color=MUTED)
    axes[0].legend(frameon=False)
    fig.suptitle("Eğitim ve doğrulama kaybı (eksenler farklı kayıpları gösterir)", color=INK)
    fig.savefig("grafikler/kayip_egrileri.png", dpi=150)
    plt.close(fig)


def plot_errors(errors, thresholds, y):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, layout="constrained")
    top = max(e.max() for e in errors.values())
    low = min(e.min() for e in errors.values())
    bins = np.geomspace(low, top, 35)
    for ax, (name, e) in zip(axes, errors.items()):
        style(ax)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.hist(e[y == 0], bins, color=BLUE, alpha=.75, label="Normal", edgecolor="white")
        ax.hist(e[y == 1], bins, color=RED, alpha=.75, label="Anomali", edgecolor="white")
        ax.axvline(thresholds[name], color=INK, lw=1.5, ls="--", label="Eşik (95. yüzdelik)")
        ax.set_xscale("log")
        ax.set_title(name, color=INK, loc="left")
        ax.set_xlabel("Yeniden oluşturma hatası (log)", color=MUTED)
    axes[0].set_ylabel("Test kaydı sayısı", color=MUTED)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig("grafikler/hata_dagilimi.png", dpi=150)
    plt.close(fig)


def plot_confusions(matrices):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for ax, (name, cm) in zip(axes, matrices.items()):
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=300)
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, v, ha="center", va="center", fontsize=15, color="white" if v > 150 else INK)
        ax.set_xticks([0, 1], ["Normal", "Anomali"])
        ax.set_yticks([0, 1], ["Normal", "Anomali"])
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Tahmin", color=MUTED)
        ax.set_title(name, color=INK, loc="left")
    axes[0].set_ylabel("Gerçek", color=MUTED)
    fig.savefig("grafikler/confusion_matrix.png", dpi=150)
    plt.close(fig)


def main():
    os.makedirs("grafikler", exist_ok=True)
    keras.utils.set_random_seed(SEED)
    df = pd.read_csv("factory_dataset.csv")
    normal, anomaly = df[df.Is_Anomaly == 0], df[df.Is_Anomaly == 1]
    train, rest = train_test_split(normal, train_size=1050, random_state=SEED)
    val, test_normal = train_test_split(rest, train_size=150, random_state=SEED)
    test = pd.concat([test_normal, anomaly])
    y_test = test.Is_Anomaly.to_numpy()

    scaler = StandardScaler().fit(train[FEATURES].to_numpy())  # yalnızca eğitim verisi
    x_train, x_val, x_test = (scaler.transform(d[FEATURES].to_numpy()).astype("float32") for d in (train, val, test))
    print("Model dışı sütunlar:", EXCLUDED)
    print(f"Eğitim girdisi {x_train.shape} = hedef {x_train.shape}; doğrulama {x_val.shape}; test {x_test.shape}")

    base = build_model()
    base.summary()
    assert base.count_params() == manual_param_count()
    print("Elle hesaplanan parametre sayısı:", manual_param_count())
    initial = base.get_weights()

    # İlk TensorFlow çağrısının kurulum maliyeti Model A'nın süresine yazılmasın.
    warm = build_model()
    compile_model(warm, "mse")
    warm.fit(x_train, x_train, validation_data=(x_val, x_val), epochs=1, batch_size=BATCH, verbose=0)

    losses = {"Model A (MSE)": "mse", "Model B (MAE)": "mae",
              "Model C (Huber)": keras.losses.Huber(delta=HUBER_DELTA)}
    rows, models, histories, errors, thresholds, matrices = [], {}, {}, {}, {}, {}
    for name, loss in losses.items():
        keras.utils.set_random_seed(SEED)  # aynı karıştırma sırası
        model = build_model()
        model.set_weights(initial)
        compile_model(model, loss)
        start = time.perf_counter()
        hist = model.fit(x_train, x_train, validation_data=(x_val, x_val),
                         epochs=EPOCHS, batch_size=BATCH, verbose=0).history
        seconds = time.perf_counter() - start

        val_error = reconstruction_error(model, x_val)
        threshold = float(np.percentile(val_error, PERCENTILE))
        test_error = reconstruction_error(model, x_test)
        pred = (test_error > threshold).astype(int)
        diff = x_test - model.predict(x_test, verbose=0)
        n = y_test == 0
        rows.append({
            "Model": name, "Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred), "F1_Score": f1_score(y_test, pred),
            "MSE_Test_Normal": np.mean(diff[n] ** 2), "MAE_Test_Normal": np.mean(np.abs(diff[n])),
            "MSE_Test_Tum": np.mean(diff ** 2), "MAE_Test_Tum": np.mean(np.abs(diff)),
            "Egitim_Suresi_sn": seconds, "Esik": threshold,
            "Egitim_Kaybi": hist["loss"][-1], "Dogrulama_Kaybi": hist["val_loss"][-1],
            "Dogrulama_Ortak_Hata": val_error.mean(),
        })
        models[name], histories[name], errors[name] = model, hist, test_error
        thresholds[name], matrices[name] = threshold, confusion_matrix(y_test, pred)

    results = pd.DataFrame(rows)
    results.round(5).to_csv("results.csv", index=False)
    print(results.round(4).T.to_string())
    for name, cm in matrices.items():
        print(name, cm.tolist())
    print("Toplam iterasyon:", len(losses) * EPOCHS * math.ceil(len(x_train) / BATCH))
    plot_losses(histories)
    plot_errors(errors, thresholds, y_test)
    plot_confusions(matrices)

    # Model seçimi yalnızca doğrulama kümesine dayanır, test sonuçlarına değil.
    best = results.loc[results.Dogrulama_Ortak_Hata.idxmin(), "Model"]
    models[best].save("anomaly_model.keras")
    joblib.dump(scaler, "scaler.joblib")
    with open("config.json", "w", encoding="utf-8") as f:
        json.dump({"model": best, "threshold": thresholds[best], "threshold_percentile": PERCENTILE,
                   "error_metric": "ölçeklenmiş özelliklerde kayıt başına MSE", "features": FEATURES,
                   "huber_delta": HUBER_DELTA, "seed": SEED}, f, ensure_ascii=False, indent=2)
    test[["Record_ID"]].assign(Error=errors[best], Is_Anomaly_Pred=(errors[best] > thresholds[best]).astype(int)) \
        .to_csv("test_predictions.csv", index=False)

    reloaded = reconstruction_error(keras.models.load_model("anomaly_model.keras"), x_test)
    assert np.allclose(reloaded, errors[best], atol=1e-6), "Yeniden yüklenen model farklı sonuç verdi"
    print(f"En iyi model: {best}; yeniden yükleme sonrası en büyük fark: {np.abs(reloaded - errors[best]).max():.2e}")


if __name__ == "__main__":
    main()
