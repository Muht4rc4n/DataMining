"""K-En Yakin Komsu (KNN) Algoritmasi ile Siniflandirma Uygulamasi.

Bu modul asagidaki adimlari kapsar:
1. Oklid (L2) ve Manhattan (L1) uzaklik metrikleri ile esit (uniform) ve
   uzaklik agirlikli (distance) oylama destekleyen sifirdan NumPy tabanli
   BasitKNN siniflandiricisinin uygulanmasi.
2. Ozellik olceklendirmenin (StandardScaler) uzaklik tabanli siniflandirma
   uzerindeki etkisinin incelenmesi (veri sizintisi olmadan egitim/test ayrimi).
3. K = 1..25 araliginda 5-katli capraz dogrulama (StratifiedKFold) ile optimal
   komsu sayisi ve uzaklik metrigi secimi (asiri/eksik ogrenme analizi).
4. Sifirdan NumPy uygulamasi ile Scikit-Learn KNeighborsClassifier sonuclarinin
   karsilastirilmasi, 2 boyutlu karar sinirlari ve karisiklik matrisi analizi.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


CIKTI_DIZINI = Path(__file__).resolve().parent / "outputs"
CIKTI_DIZINI.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
})


# =============================================================================
# 1. SIFIRDAN NUMPY ILE K-EN YAKIN KOMSU (KNN) ALGORITMASI
# =============================================================================

def uzaklik_matrisi_hesapla(
    X_sorgu: np.ndarray,
    X_egitim: np.ndarray,
    metric: Literal["euclidean", "manhattan"] = "euclidean",
) -> np.ndarray:
    """Sorgu ornekleri ile egitim ornekleri arasindaki ikili uzaklik matrisini hesaplar.

    Donus boyutu: (n_sorgu, n_egitim)
    """
    fark = X_sorgu[:, np.newaxis, :] - X_egitim[np.newaxis, :, :]
    if metric == "euclidean":
        return np.sqrt(np.sum(fark ** 2, axis=2))
    if metric == "manhattan":
        return np.sum(np.abs(fark), axis=2)
    raise ValueError(f"Desteklenmeyen uzaklik metrigi: {metric}")


class BasitKNN:
    """NumPy tabanli K-En Yakin Komsu (KNN) siniflandiricisi.

    Oklid (L2) veya Manhattan (L1) uzakligini ve esit (uniform) veya
    ters uzaklik agirlikli (distance) oylamayi destekler.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        metric: Literal["euclidean", "manhattan"] = "euclidean",
        weights: Literal["uniform", "distance"] = "uniform",
    ) -> None:
        if n_neighbors < 1:
            raise ValueError("n_neighbors en az 1 olmalidir.")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric 'euclidean' veya 'manhattan' olmalidir.")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights 'uniform' veya 'distance' olmalidir.")

        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights

        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> BasitKNN:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X ve y ornek sayilari esit olmalidir.")
        if self.n_neighbors > X_arr.shape[0]:
            raise ValueError("n_neighbors egitim ornek sayisindan buyuk olamaz.")

        self.X_train_ = X_arr
        self.y_train_ = y_arr
        self.classes_ = np.unique(y_arr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_ is None or self.y_train_ is None or self.classes_ is None:
            raise RuntimeError("Tahmin yapmadan once model fit() ile egitilmelidir.")

        X_arr = np.asarray(X, dtype=float)
        uzakliklar = uzaklik_matrisi_hesapla(X_arr, self.X_train_, metric=self.metric)

        # Her sorgu ornegi icin en yakin K komsunun indekslerini bul.
        k_indeksler = np.argsort(uzakliklar, axis=1, kind="mergesort")[:, : self.n_neighbors]
        k_uzakliklar = np.take_along_axis(uzakliklar, k_indeksler, axis=1)
        k_etiketler = self.y_train_[k_indeksler]

        tahminler = np.empty(X_arr.shape[0], dtype=self.y_train_.dtype)
        for i in range(X_arr.shape[0]):
            komsu_etiket = k_etiketler[i]
            komsu_uzaklik = k_uzakliklar[i]

            if self.weights == "uniform":
                sinif_skorlari = np.array(
                    [np.sum(komsu_etiket == c) for c in self.classes_],
                    dtype=float,
                )
            else:
                sifir_maske = komsu_uzaklik == 0.0
                if np.any(sifir_maske):
                    # Birebir ayni noktalar varsa yalnizca sifir uzaklikli komsular oylanir.
                    agirliklar = sifir_maske.astype(float)
                else:
                    agirliklar = 1.0 / komsu_uzaklik
                sinif_skorlari = np.array(
                    [np.sum(agirliklar[komsu_etiket == c]) for c in self.classes_],
                    dtype=float,
                )

            tahminler[i] = self.classes_[int(np.argmax(sinif_skorlari))]

        return tahminler


# =============================================================================
# 2. GORSELLESTIRME FONKSIYONLARI
# =============================================================================

def k_degeri_analizi_ciz(
    k_degerleri: list[int],
    sonuclar: dict[str, dict[str, list[float]]],
    secilen_k: int,
    kayit_yolu: Path,
) -> None:
    """K = 1..25 icin Oklid ve Manhattan metriklerinde egitim/CV/test dogrulugunu cizer."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    metrik_basliklari = {
        "euclidean": "Öklid Uzaklığı (L2)",
        "manhattan": "Manhattan Uzaklığı (L1)",
    }

    for ax, metrik in zip(axes, ["euclidean", "manhattan"]):
        veri = sonuclar[metrik]
        ax.plot(k_degerleri, veri["egitim"], marker="o", markersize=4, linewidth=2.0,
                color="#1f77b4", label="Eğitim Doğruluğu")
        ax.plot(k_degerleri, veri["cv"], marker="s", markersize=4.5, linewidth=2.2,
                color="#2ca02c", label="5-Katlı CV Doğruluğu")
        ax.plot(k_degerleri, veri["test"], marker="^", markersize=4.5, linewidth=2.0,
                linestyle="--", color="#ff7f0e", label="Test Doğruluğu")
        ax.axvline(secilen_k, color="#d62728", linestyle=":", linewidth=1.6,
                   label=f"Seçilen K = {secilen_k}")
        ax.set_title(metrik_basliklari[metrik], fontsize=12, fontweight="bold")
        ax.set_xlabel("Komşu Sayısı (K)", fontsize=10)
        ax.set_xticks(k_degerleri[::2])
        ax.set_ylim(0.84, 1.02)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="lower left", frameon=True, fontsize=9)

    axes[0].set_ylabel("Doğruluk (Accuracy)", fontsize=10)
    fig.suptitle("K Değerine Göre Model Performansı (Aşırı ve Eksik Öğrenme Analizi)",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)


def olceklendirme_ve_metrik_ciz(
    karsilastirma_df: pd.DataFrame,
    kayit_yolu: Path,
) -> None:
    """Olceklendirme durumu ve uzaklik/agirlik konfigurasyonlarinin dogrulugunu cizer."""
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    etiketler = karsilastirma_df["Konfigurasyon"].tolist()
    cv_skorlar = karsilastirma_df["CV_Dogruluk"].tolist()
    test_skorlar = karsilastirma_df["Test_Dogruluk"].tolist()

    x = np.arange(len(etiketler))
    genislik = 0.36

    bar1 = ax.bar(x - genislik / 2, cv_skorlar, genislik, label="5-Katlı CV Doğruluğu", color="#1f77b4", alpha=0.9)
    bar2 = ax.bar(x + genislik / 2, test_skorlar, genislik, label="Test Doğruluğu", color="#2ca02c", alpha=0.9)

    for cubuklar in (bar1, bar2):
        for bar in cubuklar:
            yukseklik = bar.get_height()
            ax.annotate(
                f"{yukseklik:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, yukseklik),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_title("Ölçeklendirme ve Mesafe/Ağırlık Seçiminin Performansa Etkisi",
                 fontsize=12.5, fontweight="bold")
    ax.set_ylabel("Doğruluk (Accuracy)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(etiketler, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0.75, 1.08)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=2, frameon=True)

    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)


def karar_sinirlari_ciz(
    X_2d_scaled: np.ndarray,
    y: np.ndarray,
    sinif_isimleri: list[str],
    ozellik_isimleri: tuple[str, str],
    k_ornekleri: list[int],
    kayit_yolu: Path,
) -> None:
    """En ayirt edici 2 ozellik uzerinde farkli K degerleri icin karar sinirlarini cizer."""
    x_min, x_max = X_2d_scaled[:, 0].min() - 0.6, X_2d_scaled[:, 0].max() + 0.6
    y_min, y_max = X_2d_scaled[:, 1].min() - 0.6, X_2d_scaled[:, 1].max() + 0.6
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 260),
        np.linspace(y_min, y_max, 260),
    )
    izgara = np.c_[xx.ravel(), yy.ravel()]

    arka_renkler = ListedColormap(["#cfe2f3", "#fce5cd", "#d9ead3"])
    nokta_renkler = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, axes = plt.subplots(1, len(k_ornekleri), figsize=(14.5, 4.8), sharex=True, sharey=True)
    alt_etiketler = {
        k_ornekleri[0]: "Aşırı Öğrenme Eğilimi (Yüksek Varyans)",
        k_ornekleri[1]: "Dengeli Karar Sınırı (Optimal K)",
        k_ornekleri[2]: "Eksik Öğrenme Eğilimi (Yüksek Yanlılık)",
    }

    for ax, k in zip(axes, k_ornekleri):
        model = BasitKNN(n_neighbors=k, metric="euclidean", weights="uniform")
        model.fit(X_2d_scaled, y)
        Z = model.predict(izgara).reshape(xx.shape)

        ax.contourf(xx, yy, Z, cmap=arka_renkler, alpha=0.85)
        for idx, isim in enumerate(sinif_isimleri):
            maske = y == idx
            ax.scatter(
                X_2d_scaled[maske, 0],
                X_2d_scaled[maske, 1],
                color=nokta_renkler[idx],
                edgecolors="#222222",
                linewidths=0.5,
                s=42,
                label=isim,
            )
        egitim_acc = accuracy_score(y, model.predict(X_2d_scaled))
        ax.set_title(f"K = {k} (Doğruluk: {egitim_acc:.3f})\n{alt_etiketler[k]}",
                     fontsize=10.5, fontweight="bold")
        ax.set_xlabel(f"{ozellik_isimleri[0]} (z-skor)", fontsize=9.5)

    axes[0].set_ylabel(f"{ozellik_isimleri[1]} (z-skor)", fontsize=9.5)
    axes[-1].legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.suptitle("K Değerinin 2 Boyutlu Karar Sınırlarına Etkisi (Iris Veri Seti)",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)


def karisiklik_matrisi_ciz(
    cm: np.ndarray,
    sinif_isimleri: list[str],
    baslik: str,
    kayit_yolu: Path,
) -> None:
    """Test seti karisiklik matrisini gorsellestirir."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=sinif_isimleri,
        yticklabels=sinif_isimleri,
        ylabel="Gerçek Sınıf",
        xlabel="Tahmin Edilen Sınıf",
        title=baslik,
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    esik = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            renk = "white" if cm[i, j] > esik else "#1a1a1a"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color=renk, fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 3. ANA CALISTIRMA AKISI
# =============================================================================

def main() -> None:
    print("=" * 72)
    print("BOLUM 1: IRIS VERI SETI - KESIF VE EGITIM/TEST AYRIMI")
    print("=" * 72)
    veri_seti = load_iris(as_frame=True)
    X_df: pd.DataFrame = veri_seti.data
    y: np.ndarray = veri_seti.target.to_numpy()
    sinif_isimleri = ["Setosa", "Versicolor", "Virginica"]

    print(f"Ornek sayisi       : {X_df.shape[0]}")
    print(f"Ozellik sayisi     : {X_df.shape[1]}")
    print(f"Eksik deger sayisi : {int(X_df.isna().sum().sum())}")
    print(f"Sinif dagilimi     : {dict(zip(sinif_isimleri, np.bincount(y).tolist()))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X_df.to_numpy(),
        y,
        test_size=0.25,
        stratify=y,
        random_state=42,
    )
    print(f"Egitim / Test bolunmesi: {len(X_train)} egitim, {len(X_test)} test ornegi")

    olcekleyici = StandardScaler()
    X_train_scaled = olcekleyici.fit_transform(X_train)
    X_test_scaled = olcekleyici.transform(X_test)

    print("\n" + "=" * 72)
    print("BOLUM 2: K DEGERI VE UZAKLIK METRIGI ANALIZI (K = 1..25)")
    print("=" * 72)
    k_degerleri = list(range(1, 26))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sonuclar: dict[str, dict[str, list[float]]] = {
        "euclidean": {"egitim": [], "cv": [], "test": []},
        "manhattan": {"egitim": [], "cv": [], "test": []},
    }

    en_iyi_cv = -1.0
    en_iyi_metrik: Literal["euclidean", "manhattan"] = "euclidean"
    en_iyi_k = 5

    for metrik in ("euclidean", "manhattan"):
        for k in k_degerleri:
            boru_hatti = Pipeline([
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k, metric=metrik)),
            ])
            cv_skor = float(np.mean(cross_val_score(boru_hatti, X_train, y_train, cv=cv, scoring="accuracy")))

            model = KNeighborsClassifier(n_neighbors=k, metric=metrik)
            model.fit(X_train_scaled, y_train)
            egitim_acc = float(accuracy_score(y_train, model.predict(X_train_scaled)))
            test_acc = float(accuracy_score(y_test, model.predict(X_test_scaled)))

            sonuclar[metrik]["egitim"].append(egitim_acc)
            sonuclar[metrik]["cv"].append(cv_skor)
            sonuclar[metrik]["test"].append(test_acc)

            if cv_skor > en_iyi_cv:
                en_iyi_cv = cv_skor
                en_iyi_metrik = metrik
                en_iyi_k = k

    ozet_satirlar = []
    for idx, k in enumerate(k_degerleri):
        if k in (1, 3, 5, 7, 9, 11, 15, 21, 25) or k == en_iyi_k:
            ozet_satirlar.append({
                "K": k,
                "Oklid_Egitim": round(sonuclar["euclidean"]["egitim"][idx], 4),
                "Oklid_CV": round(sonuclar["euclidean"]["cv"][idx], 4),
                "Oklid_Test": round(sonuclar["euclidean"]["test"][idx], 4),
                "Manhattan_CV": round(sonuclar["manhattan"]["cv"][idx], 4),
                "Manhattan_Test": round(sonuclar["manhattan"]["test"][idx], 4),
            })
    print(pd.DataFrame(ozet_satirlar).to_string(index=False))
    print(
        f"\n5-Katli CV'ye gore en iyi konfigurasyon: "
        f"metric='{en_iyi_metrik}', K={en_iyi_k} (CV = {en_iyi_cv:.4f})"
    )

    print("\n" + "=" * 72)
    print("BOLUM 3: OLCEKLENDIRME VE OYLAMA YONTEMI KARSILASTIRMASI")
    print("=" * 72)
    konfig_listesi = [
        ("Ham Veri (Oklid, Uniform)", False, "euclidean", "uniform"),
        ("Olcekli (Oklid, Uniform)", True, "euclidean", "uniform"),
        ("Olcekli (Oklid, Distance)", True, "euclidean", "distance"),
        ("Olcekli (Manhattan, Uniform)", True, "manhattan", "uniform"),
        ("Olcekli (Manhattan, Distance)", True, "manhattan", "distance"),
    ]
    konfig_satirlar = []
    for ad, olcekle, metrik, agirlik in konfig_listesi:
        if olcekle:
            boru = Pipeline([
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=en_iyi_k, metric=metrik, weights=agirlik)),
            ])
            cv_ort = float(np.mean(cross_val_score(boru, X_train, y_train, cv=cv, scoring="accuracy")))
            mdl = KNeighborsClassifier(n_neighbors=en_iyi_k, metric=metrik, weights=agirlik)
            mdl.fit(X_train_scaled, y_train)
            test_tahmin = mdl.predict(X_test_scaled)
        else:
            mdl = KNeighborsClassifier(n_neighbors=en_iyi_k, metric=metrik, weights=agirlik)
            cv_ort = float(np.mean(cross_val_score(mdl, X_train, y_train, cv=cv, scoring="accuracy")))
            mdl.fit(X_train, y_train)
            test_tahmin = mdl.predict(X_test)

        konfig_satirlar.append({
            "Konfigurasyon": ad,
            "CV_Dogruluk": round(cv_ort, 4),
            "Test_Dogruluk": round(float(accuracy_score(y_test, test_tahmin)), 4),
        })
    konfig_df = pd.DataFrame(konfig_satirlar)
    print(konfig_df.to_string(index=False))

    print("\n" + "=" * 72)
    print("BOLUM 4: SIFIRDAN NUMPY KNN vs SCIKIT-LEARN KNeighborsClassifier")
    print("=" * 72)
    sifirdan_model = BasitKNN(n_neighbors=en_iyi_k, metric=en_iyi_metrik, weights="uniform")
    sifirdan_model.fit(X_train_scaled, y_train)
    sifirdan_tahmin = sifirdan_model.predict(X_test_scaled)

    sklearn_model = KNeighborsClassifier(n_neighbors=en_iyi_k, metric=en_iyi_metrik, weights="uniform")
    sklearn_model.fit(X_train_scaled, y_train)
    sklearn_tahmin = sklearn_model.predict(X_test_scaled)

    birebir_eslesme = bool(np.array_equal(sifirdan_tahmin, sklearn_tahmin))
    karsilastirma_df = pd.DataFrame([
        {
            "Model": f"BasitKNN (NumPy, {en_iyi_metrik}, K={en_iyi_k})",
            "Accuracy": round(float(accuracy_score(y_test, sifirdan_tahmin)), 4),
            "Precision_Macro": round(float(precision_score(y_test, sifirdan_tahmin, average="macro")), 4),
            "Recall_Macro": round(float(recall_score(y_test, sifirdan_tahmin, average="macro")), 4),
            "F1_Macro": round(float(f1_score(y_test, sifirdan_tahmin, average="macro")), 4),
        },
        {
            "Model": f"Scikit-Learn KNeighborsClassifier ({en_iyi_metrik}, K={en_iyi_k})",
            "Accuracy": round(float(accuracy_score(y_test, sklearn_tahmin)), 4),
            "Precision_Macro": round(float(precision_score(y_test, sklearn_tahmin, average="macro")), 4),
            "Recall_Macro": round(float(recall_score(y_test, sklearn_tahmin, average="macro")), 4),
            "F1_Macro": round(float(f1_score(y_test, sklearn_tahmin, average="macro")), 4),
        },
    ])
    print(karsilastirma_df.to_string(index=False))
    print(f"\nTahminlerin birebir eslesme durumu: {birebir_eslesme}")

    print("\nScikit-Learn Siniflandirma Raporu (Test Seti):")
    print(classification_report(y_test, sklearn_tahmin, target_names=sinif_isimleri, digits=4))

    # Gorsellerin olusturulmasi
    k_degeri_analizi_ciz(
        k_degerleri,
        sonuclar,
        en_iyi_k,
        CIKTI_DIZINI / "k_degeri_analizi.png",
    )
    olceklendirme_ve_metrik_ciz(
        konfig_df,
        CIKTI_DIZINI / "mesafe_ve_olceklendirme.png",
    )

    # 2 boyutlu karar sinirlari icin Petal Length (2) ve Petal Width (3) secilir.
    X_2d = StandardScaler().fit_transform(X_df.iloc[:, [2, 3]].to_numpy())
    karar_sinirlari_ciz(
        X_2d,
        y,
        sinif_isimleri,
        ("Taç Yaprak Uzunluğu (Petal Length)", "Taç Yaprak Genişliği (Petal Width)"),
        [1, en_iyi_k, 25],
        CIKTI_DIZINI / "karar_sinirlari.png",
    )
    karisiklik_matrisi_ciz(
        confusion_matrix(y_test, sklearn_tahmin),
        sinif_isimleri,
        f"Karışıklık Matrisi (metric={en_iyi_metrik}, K={en_iyi_k})",
        CIKTI_DIZINI / "karisiklik_matrisi.png",
    )
    print(f"Gorseller '{CIKTI_DIZINI.name}/' dizinine kaydedildi.")


if __name__ == "__main__":
    main()
