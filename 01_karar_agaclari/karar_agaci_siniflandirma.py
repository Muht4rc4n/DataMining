"""Karar Agaclari (Decision Trees) ile Siniflandirma Uygulamasi.

Bu modul iki asamali bir inceleme sunar:
1. Entropi, Gini indeksi ve Bilgi Kazanci (Information Gain) kavramlarinin
   sifirdan NumPy ile uygulanmasi ve basit bir karar agaci siniflandiricisinin
   insasi.
2. Scikit-Learn kutuphanesi ile gercek bir veri seti (Wisconsin Meme Kanseri
   Tani Veri Seti) uzerinde model egitimi, capraz dogrulama, derinlik budama
   analizi ve performans karsilastirmasi.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


CIKTI_DIZINI = Path(__file__).resolve().parent / "outputs"
CIKTI_DIZINI.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
})


# =============================================================================
# 1. TEMEL SAFLIK (IMPURITY) OLCUTLERI VE SIFIRDAN KARAR AGACI
# =============================================================================

def entropi_hesapla(y: np.ndarray) -> float:
    """Verilen hedef dizisinin Shannon entropisini hesaplar.

    Formul: H(S) = -sum(p_i * log2(p_i))
    """
    if len(y) == 0:
        return 0.0
    _, sayimlar = np.unique(y, return_counts=True)
    olasiliklar = sayimlar / len(y)
    olasiliklar = olasiliklar[olasiliklar > 0]
    return float(-np.sum(olasiliklar * np.log2(olasiliklar)))


def gini_hesapla(y: np.ndarray) -> float:
    """Verilen hedef dizisinin Gini safsizlik indeksini hesaplar.

    Formul: Gini(S) = 1 - sum(p_i^2)
    """
    if len(y) == 0:
        return 0.0
    _, sayimlar = np.unique(y, return_counts=True)
    olasiliklar = sayimlar / len(y)
    return float(1.0 - np.sum(olasiliklar ** 2))


def bilgi_kazanci_kategorik(ozellik_sutunu: pd.Series, hedef: pd.Series) -> tuple[float, float]:
    """Kategorik bir ozellik uzerinden bolunme sonrasi agirlikli entropi ve bilgi kazancini doner."""
    baslangic_entropisi = entropi_hesapla(hedef.to_numpy())
    toplam_ornek = len(hedef)
    agirlikli_entropi = 0.0

    for kategori in ozellik_sutunu.unique():
        alt_hedef = hedef[ozellik_sutunu == kategori].to_numpy()
        agirlik = len(alt_hedef) / toplam_ornek
        agirlikli_entropi += agirlik * entropi_hesapla(alt_hedef)

    kazanc = baslangic_entropisi - agirlikli_entropi
    return agirlikli_entropi, kazanc


def kategorik_entropi_ornegi_calistir() -> pd.DataFrame:
    """ID3 mantigini gostermek icin 14 kayitlik klasik kategorik veri seti uzerinde bilgi kazanci hesaplar."""
    veri = pd.DataFrame({
        "Hava": [
            "Gunesli", "Gunesli", "Bulutlu", "Yagmurlu", "Yagmurlu",
            "Yagmurlu", "Bulutlu", "Gunesli", "Gunesli", "Yagmurlu",
            "Gunesli", "Bulutlu", "Bulutlu", "Yagmurlu",
        ],
        "Sicaklik": [
            "Sicak", "Sicak", "Sicak", "Ilik", "Soguk",
            "Soguk", "Soguk", "Ilik", "Soguk", "Ilik",
            "Ilik", "Ilik", "Sicak", "Ilik",
        ],
        "Nem": [
            "Yuksek", "Yuksek", "Yuksek", "Yuksek", "Normal",
            "Normal", "Normal", "Yuksek", "Normal", "Normal",
            "Normal", "Yuksek", "Normal", "Yuksek",
        ],
        "Ruzgar": [
            "Zayif", "Guclu", "Zayif", "Zayif", "Zayif",
            "Guclu", "Guclu", "Zayif", "Zayif", "Zayif",
            "Guclu", "Guclu", "Zayif", "Guclu",
        ],
        "Karar": [
            "Hayir", "Hayir", "Evet", "Evet", "Evet",
            "Hayir", "Evet", "Hayir", "Evet", "Evet",
            "Evet", "Evet", "Evet", "Hayir",
        ],
    })

    baslangic_h = entropi_hesapla(veri["Karar"].to_numpy())
    satirlar = []
    for sutun in ["Hava", "Sicaklik", "Nem", "Ruzgar"]:
        alt_h, kazanc = bilgi_kazanci_kategorik(veri[sutun], veri["Karar"])
        satirlar.append({
            "Ozellik": sutun,
            "Baslangic_Entropisi": round(baslangic_h, 4),
            "Bolunme_Sonrasi_Entropi": round(alt_h, 4),
            "Bilgi_Kazanci": round(kazanc, 4),
        })

    sonuc_df = pd.DataFrame(satirlar).sort_values("Bilgi_Kazanci", ascending=False).reset_index(drop=True)
    return sonuc_df


@dataclass
class _Dugum:
    """Karar agacindaki ic karar dugumu veya yaprak dugumu."""

    ozellik_indeksi: Optional[int] = None
    esik_deger: Optional[float] = None
    sol: Optional[_Dugum] = None
    sag: Optional[_Dugum] = None
    sinif_tahmini: Optional[int] = None

    @property
    def yaprak_mi(self) -> bool:
        return self.sinif_tahmini is not None


class BasitKararAgaci:
    """Sayisal veriler icin sifirdan NumPy ile gelistirilmis ikili karar agaci siniflandiricisi.

    Desteklenen bolunme kriterleri: 'gini' ve 'entropy'.
    """

    def __init__(
        self,
        kriter: str = "gini",
        max_depth: int = 5,
        min_samples_split: int = 2,
    ) -> None:
        if kriter not in ("gini", "entropy"):
            raise ValueError("kriter parametresi 'gini' veya 'entropy' olmalidir.")
        self.kriter = kriter
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.kok: Optional[_Dugum] = None

    def _safsizlik(self, y: np.ndarray) -> float:
        if self.kriter == "entropy":
            return entropi_hesapla(y)
        return gini_hesapla(y)

    def _en_iyi_bolunmeyi_bul(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[Optional[int], Optional[float], float]:
        """Tum ozellikler ve esik adaylari arasindan safsizligi en cok azaltan bolunmeyi secer."""
        ornek_sayisi, ozellik_sayisi = X.shape
        if ornek_sayisi < self.min_samples_split:
            return None, None, 0.0

        ebeveyn_safsizlik = self._safsizlik(y)
        en_iyi_kazanc = 0.0
        en_iyi_ozellik: Optional[int] = None
        en_iyi_esik: Optional[float] = None

        for ozellik_idx in range(ozellik_sayisi):
            degerler = X[:, ozellik_idx]
            sirali_benzersiz = np.unique(degerler)
            if len(sirali_benzersiz) <= 1:
                continue

            # Ardisik benzersiz degerlerin orta noktalari esik adayi olarak degerlendirilir.
            esik_adaylari = (sirali_benzersiz[:-1] + sirali_benzersiz[1:]) / 2.0

            for esik in esik_adaylari:
                sol_maske = degerler <= esik
                sol_sayi = int(np.sum(sol_maske))
                sag_sayi = ornek_sayisi - sol_sayi
                if sol_sayi == 0 or sag_sayi == 0:
                    continue

                sol_saf = self._safsizlik(y[sol_maske])
                sag_saf = self._safsizlik(y[~sol_maske])
                agirlikli_saf = (sol_sayi / ornek_sayisi) * sol_saf + (sag_sayi / ornek_sayisi) * sag_saf
                kazanc = ebeveyn_safsizlik - agirlikli_saf

                if kazanc > en_iyi_kazanc:
                    en_iyi_kazanc = kazanc
                    en_iyi_ozellik = ozellik_idx
                    en_iyi_esik = float(esik)

        return en_iyi_ozellik, en_iyi_esik, en_iyi_kazanc

    @staticmethod
    def _cogunluk_sinifi(y: np.ndarray) -> int:
        siniflar, sayimlar = np.unique(y, return_counts=True)
        return int(siniflar[np.argmax(sayimlar)])

    def _agac_olustur(self, X: np.ndarray, y: np.ndarray, derinlik: int) -> _Dugum:
        # Durdurma kosullari: saf dugum, maksimum derinlik veya yetersiz ornek sayisi.
        if (
            len(np.unique(y)) == 1
            or derinlik >= self.max_depth
            or len(y) < self.min_samples_split
        ):
            return _Dugum(sinif_tahmini=self._cogunluk_sinifi(y))

        ozellik_idx, esik, kazanc = self._en_iyi_bolunmeyi_bul(X, y)
        if ozellik_idx is None or esik is None or kazanc <= 1e-12:
            return _Dugum(sinif_tahmini=self._cogunluk_sinifi(y))

        sol_maske = X[:, ozellik_idx] <= esik
        sol_dugum = self._agac_olustur(X[sol_maske], y[sol_maske], derinlik + 1)
        sag_dugum = self._agac_olustur(X[~sol_maske], y[~sol_maske], derinlik + 1)

        return _Dugum(
            ozellik_indeksi=ozellik_idx,
            esik_deger=esik,
            sol=sol_dugum,
            sag=sag_dugum,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> BasitKararAgaci:
        self.kok = self._agac_olustur(np.asarray(X, dtype=float), np.asarray(y, dtype=int), 0)
        return self

    def _tek_tahmin(self, ornek: np.ndarray, dugum: _Dugum) -> int:
        while not dugum.yaprak_mi:
            assert dugum.ozellik_indeksi is not None and dugum.esik_deger is not None
            if ornek[dugum.ozellik_indeksi] <= dugum.esik_deger:
                assert dugum.sol is not None
                dugum = dugum.sol
            else:
                assert dugum.sag is not None
                dugum = dugum.sag
        assert dugum.sinif_tahmini is not None
        return dugum.sinif_tahmini

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.kok is None:
            raise RuntimeError("Tahmin yapmadan once model fit() ile egitilmelidir.")
        X_arr = np.asarray(X, dtype=float)
        return np.array([self._tek_tahmin(satir, self.kok) for satir in X_arr], dtype=int)


# =============================================================================
# 2. GORSELLESTIRME FONKSIYONLARI
# =============================================================================

def derinlik_analizi_ciz(
    derinlikler: list[int],
    sonuclar: dict[str, dict[str, list[float]]],
    kayit_yolu: Path,
) -> None:
    """Maksimum derinliğe göre eğitim, test ve çapraz doğrulama doğruluklarını çizer."""
    fig, eksenler = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    kriter_basliklari = {
        "gini": "Gini İndeksi Kriteri",
        "entropy": "Entropi (Bilgi Kazancı) Kriteri",
    }

    for eksen, kriter in zip(eksenler, ["gini", "entropy"]):
        veri = sonuclar[kriter]
        eksen.plot(derinlikler, veri["egitim"], marker="o", linewidth=2, label="Eğitim Doğruluğu", color="#1f77b4")
        eksen.plot(derinlikler, veri["test"], marker="s", linewidth=2, label="Test Doğruluğu", color="#d62728")
        eksen.plot(derinlikler, veri["cv"], marker="^", linewidth=2, linestyle="--", label="5-Katlı CV Ortalaması", color="#2ca02c")
        eksen.set_title(kriter_basliklari[kriter], fontsize=12, fontweight="bold")
        eksen.set_xlabel("Maksimum Ağaç Derinliği (max_depth)", fontsize=10)
        eksen.set_xticks(derinlikler)
        eksen.grid(True, linestyle=":", alpha=0.6)
        eksen.legend(loc="lower right", frameon=True)

    eksenler[0].set_ylabel("Doğruluk (Accuracy)", fontsize=10)
    eksenler[0].set_ylim(0.85, 1.01)
    fig.suptitle("Karar Ağacı Derinliğinin Genelleme Performansına Etkisi", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)


def karisiklik_matrisi_ciz(
    cm: np.ndarray,
    sinif_isimleri: list[str],
    baslik: str,
    kayit_yolu: Path,
) -> None:
    """Karışıklık matrisini (Confusion Matrix) ısı haritası olarak kaydeder."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(sinif_isimleri)),
        yticks=np.arange(len(sinif_isimleri)),
        xticklabels=sinif_isimleri,
        yticklabels=sinif_isimleri,
        ylabel="Gerçek Sınıf",
        xlabel="Tahmin Edilen Sınıf",
        title=baslik,
    )
    ax.title.set_fontweight("bold")

    esik = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            renk = "white" if cm[i, j] > esik else "#1a1a1a"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=renk, fontsize=14, fontweight="bold")

    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)


def ozellik_onemleri_ciz(
    ozellik_isimleri: np.ndarray,
    onem_skorlari: np.ndarray,
    kayit_yolu: Path,
    ilk_n: int = 10,
) -> None:
    """Bölünmede kullanılan en belirleyici özellikleri yatay çubuk grafiği olarak kaydeder."""
    aktif_maske = onem_skorlari > 0
    aktif_isimler = ozellik_isimleri[aktif_maske]
    aktif_skorlar = onem_skorlari[aktif_maske]

    sirali_idx = np.argsort(aktif_skorlar)[::-1][:ilk_n]
    secilen_isimler = aktif_isimler[sirali_idx][::-1]
    secilen_skorlar = aktif_skorlar[sirali_idx][::-1]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    renkler = plt.cm.viridis(np.linspace(0.25, 0.85, len(secilen_isimler)))
    cubuklar = ax.barh(secilen_isimler, secilen_skorlar, color=renkler, edgecolor="#222222", linewidth=0.5)

    for cubuk, skor in zip(cubuklar, secilen_skorlar):
        ax.text(
            skor + 0.008,
            cubuk.get_y() + cubuk.get_height() / 2.0,
            f"{skor:.4f}",
            va="center",
            fontsize=9.5,
        )

    ax.set_xlabel("Önem Skoru (Safsızlık Azalması)", fontsize=10)
    ax.set_title("Karar Ağacında Kullanılan Özelliklerin Önem Düzeyleri", fontsize=13, fontweight="bold")
    ax.set_xlim(0, max(secilen_skorlar) * 1.16)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)


def agac_yapisi_ciz(
    model: DecisionTreeClassifier,
    ozellik_isimleri: list[str],
    sinif_isimleri: list[str],
    kayit_yolu: Path,
) -> None:
    """Eğitilmiş karar ağacının dallanma yapısını görselleştirir."""
    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(
        model,
        feature_names=ozellik_isimleri,
        class_names=sinif_isimleri,
        filled=True,
        rounded=True,
        fontsize=9,
        proportion=False,
        impurity=True,
        ax=ax,
    )
    ax.set_title(
        f"En İyi Karar Ağacı Yapısı (Kriter={model.criterion}, max_depth={model.max_depth})",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 3. ANA CALISTIRMA AKISI
# =============================================================================

def main() -> None:
    print("=" * 72)
    print("BOLUM 1: KATEGORIK VERI UZERINDE ENTROPI VE BILGI KAZANCI ANALIZI")
    print("=" * 72)
    kat_sonuc = kategorik_entropi_ornegi_calistir()
    print(kat_sonuc.to_string(index=False))
    print(f"\nKok dugum olarak secilen ozellik: {kat_sonuc.iloc[0]['Ozellik']} "
          f"(Bilgi Kazanci = {kat_sonuc.iloc[0]['Bilgi_Kazanci']:.4f})")

    print("\n" + "=" * 72)
    print("BOLUM 2: WISCONSIN MEME KANSERI VERI SETI - KESIF VE HAZIRLIK")
    print("=" * 72)
    veri_seti = load_breast_cancer(as_frame=True)
    X_df: pd.DataFrame = veri_seti.data
    y_ser: pd.Series = veri_seti.target
    sinif_isimleri_tr = ["Kotu Huylu (Malignant)", "Iyi Huylu (Benign)"]

    print(f"Ornek sayisi       : {X_df.shape[0]}")
    print(f"Ozellik sayisi     : {X_df.shape[1]}")
    print(f"Eksik deger sayisi : {int(X_df.isna().sum().sum())}")
    sinif_sayimlari = y_ser.value_counts().sort_index()
    for idx, adet in sinif_sayimlari.items():
        print(f"Sinif {idx} ({sinif_isimleri_tr[idx]}): {adet} ornek (%{adet / len(y_ser) * 100:.1f})")

    X_train, X_test, y_train, y_test = train_test_split(
        X_df.to_numpy(),
        y_ser.to_numpy(),
        test_size=0.20,
        stratify=y_ser.to_numpy(),
        random_state=42,
    )
    print(f"\nEgitim seti boyutu : {X_train.shape[0]} ornek")
    print(f"Test seti boyutu   : {X_test.shape[0]} ornek")

    print("\n" + "=" * 72)
    print("BOLUM 3: DERINLIK (PRUNING) VE KRITER KARSILASTIRMASI (5-KATLI CV)")
    print("=" * 72)
    derinlikler = list(range(1, 11))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    analiz_sonuclari: dict[str, dict[str, list[float]]] = {
        "gini": {"egitim": [], "test": [], "cv": []},
        "entropy": {"egitim": [], "test": [], "cv": []},
    }

    en_iyi_cv_skor = -1.0
    en_iyi_kriter = "gini"
    en_iyi_derinlik = 3

    for kriter in ["gini", "entropy"]:
        for derinlik in derinlikler:
            model = DecisionTreeClassifier(
                criterion=kriter,
                max_depth=derinlik,
                random_state=42,
            )
            cv_skorlari = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
            cv_ort = float(np.mean(cv_skorlari))

            model.fit(X_train, y_train)
            egitim_acc = float(accuracy_score(y_train, model.predict(X_train)))
            test_acc = float(accuracy_score(y_test, model.predict(X_test)))

            analiz_sonuclari[kriter]["egitim"].append(egitim_acc)
            analiz_sonuclari[kriter]["test"].append(test_acc)
            analiz_sonuclari[kriter]["cv"].append(cv_ort)

            if cv_ort > en_iyi_cv_skor:
                en_iyi_cv_skor = cv_ort
                en_iyi_kriter = kriter
                en_iyi_derinlik = derinlik

    ozet_satirlar = []
    for i, d in enumerate(derinlikler):
        ozet_satirlar.append({
            "max_depth": d,
            "Gini_CV": round(analiz_sonuclari["gini"]["cv"][i], 4),
            "Gini_Test": round(analiz_sonuclari["gini"]["test"][i], 4),
            "Entropi_CV": round(analiz_sonuclari["entropy"]["cv"][i], 4),
            "Entropi_Test": round(analiz_sonuclari["entropy"]["test"][i], 4),
        })
    print(pd.DataFrame(ozet_satirlar).to_string(index=False))
    print(
        f"\nCapraz dogrulamaya gore en iyi konfigurasyon: "
        f"kriter='{en_iyi_kriter}', max_depth={en_iyi_derinlik} (5-Katli CV = {en_iyi_cv_skor:.4f})"
    )

    print("\n" + "=" * 72)
    print("BOLUM 4: SIFIRDAN UYGULAMA vs SCIKIT-LEARN KARSILASTIRMASI")
    print("=" * 72)
    sifirdan_model = BasitKararAgaci(kriter=en_iyi_kriter, max_depth=en_iyi_derinlik)
    sifirdan_model.fit(X_train, y_train)
    sifirdan_tahmin = sifirdan_model.predict(X_test)

    sklearn_model = DecisionTreeClassifier(
        criterion=en_iyi_kriter,
        max_depth=en_iyi_derinlik,
        random_state=42,
    )
    sklearn_model.fit(X_train, y_train)
    sklearn_tahmin = sklearn_model.predict(X_test)

    karsilastirma_df = pd.DataFrame([
        {
            "Model": f"BasitKararAgaci (NumPy, {en_iyi_kriter}, d={en_iyi_derinlik})",
            "Accuracy": round(accuracy_score(y_test, sifirdan_tahmin), 4),
            "Precision": round(precision_score(y_test, sifirdan_tahmin), 4),
            "Recall": round(recall_score(y_test, sifirdan_tahmin), 4),
            "F1_Score": round(f1_score(y_test, sifirdan_tahmin), 4),
        },
        {
            "Model": f"Scikit-Learn DecisionTree ({en_iyi_kriter}, d={en_iyi_derinlik})",
            "Accuracy": round(accuracy_score(y_test, sklearn_tahmin), 4),
            "Precision": round(precision_score(y_test, sklearn_tahmin), 4),
            "Recall": round(recall_score(y_test, sklearn_tahmin), 4),
            "F1_Score": round(f1_score(y_test, sklearn_tahmin), 4),
        },
    ])
    print(karsilastirma_df.to_string(index=False))

    print("\nScikit-Learn Siniflandirma Raporu (Test Seti):")
    print(classification_report(y_test, sklearn_tahmin, target_names=sinif_isimleri_tr, digits=4))

    # Görsellerin oluşturulması
    derinlik_analizi_ciz(derinlikler, analiz_sonuclari, CIKTI_DIZINI / "derinlik_analizi.png")
    karisiklik_matrisi_ciz(
        confusion_matrix(y_test, sklearn_tahmin),
        ["Kötü Huylu", "İyi Huylu"],
        f"Karışıklık Matrisi (kriter={en_iyi_kriter}, max_depth={en_iyi_derinlik})",
        CIKTI_DIZINI / "karisiklik_matrisi.png",
    )
    ozellik_onemleri_ciz(
        X_df.columns.to_numpy(),
        sklearn_model.feature_importances_,
        CIKTI_DIZINI / "ozellik_onemleri.png",
        ilk_n=10,
    )
    agac_yapisi_ciz(
        sklearn_model,
        list(X_df.columns),
        ["Kötü Huylu", "İyi Huylu"],
        CIKTI_DIZINI / "karar_agaci_yapisi.png",
    )
    print(f"Gorseller '{CIKTI_DIZINI.name}/' dizinine kaydedildi.")


if __name__ == "__main__":
    main()
