"""K-Means Algoritmasi ile Gozetimsiz Kumeleme Uygulamasi.

Bu modul asagidaki adimlari kapsar:
1. Oklid uzakligi ve K-Means++ baslangic secimi ile sifirdan NumPy tabanli
   K-Means algoritmasinin uygulanmasi.
2. Ozellik olceklendirmenin (StandardScaler) uzaklik tabanli kumeleme uzerindeki
   etkisinin nicel olarak incelenmesi.
3. Dirsek (Elbow - WCSS) yontemi ve Silhouette skoru ile optimal kume sayisinin
   (K) belirlenmesi.
4. Sifirdan uygulama ile Scikit-Learn KMeans sonuclarinin karsilastirilmasi,
   PCA tabanli 2 boyutlu gorsellestirme ve kume profili analizi.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    silhouette_score,
)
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
# 1. SIFIRDAN NUMPY ILE K-MEANS ALGORITMASI
# =============================================================================

def oklid_uzaklik_matrisi(X: np.ndarray, merkezler: np.ndarray) -> np.ndarray:
    """Her veri noktasi ile her kume merkezi arasindaki Oklid uzakligini hesaplar.

    Donus boyutu: (n_samples, n_clusters)
    """
    fark = X[:, np.newaxis, :] - merkezler[np.newaxis, :, :]
    return np.sqrt(np.sum(fark ** 2, axis=2))


class BasitKMeans:
    """NumPy tabanli K-Means kumeleme uygulamasi.

    Baslangic merkezlerini K-Means++ stratejisi ile secerek yerel minimumlara
    takilma olasiligini azaltir ve yakinsama surecini kaydeder.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: Optional[int] = 42,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters en az 1 olmalidir.")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.cluster_centers_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: float = 0.0
        self.n_iter_: int = 0
        self.wcss_gecmisi_: list[float] = []

    def _kmeans_plusplus_baslat(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """K-Means++ yontemiyle baslangic merkezlerini olasiliksal olarak secer."""
        n_ornek, n_ozellik = X.shape
        merkezler = np.empty((self.n_clusters, n_ozellik), dtype=float)

        ilk_indeks = int(rng.integers(0, n_ornek))
        merkezler[0] = X[ilk_indeks]

        for k in range(1, self.n_clusters):
            uzakliklar = oklid_uzaklik_matrisi(X, merkezler[:k])
            en_yakin_kare = np.min(uzakliklar, axis=1) ** 2
            toplam = float(np.sum(en_yakin_kare))
            if toplam == 0.0:
                secilen_idx = int(rng.integers(0, n_ornek))
            else:
                olasiliklar = en_yakin_kare / toplam
                secilen_idx = int(rng.choice(n_ornek, p=olasiliklar))
            merkezler[k] = X[secilen_idx]

        return merkezler

    def fit(self, X: np.ndarray) -> BasitKMeans:
        X_arr = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        merkezler = self._kmeans_plusplus_baslat(X_arr, rng)
        self.wcss_gecmisi_ = []

        etiketler = np.zeros(X_arr.shape[0], dtype=int)
        for iterasyon in range(1, self.max_iter + 1):
            # Adim 1: Her ornegi en yakin kume merkezine ata.
            uzakliklar = oklid_uzaklik_matrisi(X_arr, merkezler)
            etiketler = np.argmin(uzakliklar, axis=1)

            # Kume ici kareler toplami (WCSS / Inertia) kaydi.
            en_yakin_uzaklik = uzakliklar[np.arange(X_arr.shape[0]), etiketler]
            wcss = float(np.sum(en_yakin_uzaklik ** 2))
            self.wcss_gecmisi_.append(wcss)

            # Adim 2: Kume merkezlerini guncelle.
            yeni_merkezler = np.empty_like(merkezler)
            for k in range(self.n_clusters):
                kume_uyeleri = X_arr[etiketler == k]
                if len(kume_uyeleri) > 0:
                    yeni_merkezler[k] = np.mean(kume_uyeleri, axis=0)
                else:
                    # Bos kume olusursa en uzak nokta yeni merkez olarak atanir.
                    en_uzak_idx = int(np.argmax(en_yakin_uzaklik))
                    yeni_merkezler[k] = X_arr[en_uzak_idx]

            kayma = float(np.linalg.norm(yeni_merkezler - merkezler))
            merkezler = yeni_merkezler
            self.n_iter_ = iterasyon

            if kayma <= self.tol:
                break

        son_uzakliklar = oklid_uzaklik_matrisi(X_arr, merkezler)
        etiketler = np.argmin(son_uzakliklar, axis=1)
        son_wcss = float(np.sum(son_uzakliklar[np.arange(X_arr.shape[0]), etiketler] ** 2))

        self.cluster_centers_ = merkezler
        self.labels_ = etiketler
        self.inertia_ = son_wcss
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Tahmin yapmadan once model fit() ile egitilmelidir.")
        uzakliklar = oklid_uzaklik_matrisi(np.asarray(X, dtype=float), self.cluster_centers_)
        return np.argmin(uzakliklar, axis=1)


# =============================================================================
# 2. GORSELLESTIRME FONKSIYONLARI
# =============================================================================

def elbow_ve_silhouette_ciz(
    k_degerleri: list[int],
    wcss_listesi: list[float],
    silhouette_listesi: list[float],
    secilen_k: int,
    kayit_yolu: Path,
) -> None:
    """Dirsek (Elbow) ve Silhouette skor grafiklerini yan yana kaydeder."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(k_degerleri, wcss_listesi, marker="o", linewidth=2.2, color="#1f77b4")
    ax1.axvline(secilen_k, color="#d62728", linestyle="--", linewidth=1.4, label=f"Seçilen K = {secilen_k}")
    ax1.set_title("Dirsek (Elbow) Yöntemi - WCSS (Inertia)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Küme Sayısı (K)", fontsize=10)
    ax1.set_ylabel("Küme İçi Kareler Toplamı (WCSS)", fontsize=10)
    ax1.set_xticks(k_degerleri)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(frameon=True)

    ax2.plot(k_degerleri, silhouette_listesi, marker="s", linewidth=2.2, color="#2ca02c")
    ax2.axvline(secilen_k, color="#d62728", linestyle="--", linewidth=1.4, label=f"En Yüksek Silhouette (K = {secilen_k})")
    ax2.set_title("Küme Sayısına Göre Silhouette Skoru", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Küme Sayısı (K)", fontsize=10)
    ax2.set_ylabel("Ortalama Silhouette Skoru", fontsize=10)
    ax2.set_xticks(k_degerleri)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(frameon=True)

    fig.suptitle("Optimal Küme Sayısının Belirlenmesi", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)


def pca_kume_gorsellestir(
    X_scaled: np.ndarray,
    kume_etiketleri: np.ndarray,
    merkezler_scaled: np.ndarray,
    gercek_etiketler: np.ndarray,
    kayit_yolu: Path,
) -> tuple[float, float]:
    """13 boyutlu veriyi PCA ile 2 boyuta indirgeyerek K-Means kümelerini ve referans sınıfları çizer."""
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    merkezler_pca = pca.transform(merkezler_scaled)
    varyans_oranlari = pca.explained_variance_ratio_ * 100.0

    renkler = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), sharex=True, sharey=True)

    for k in np.unique(kume_etiketleri):
        maske = kume_etiketleri == k
        # Görsel karşılaştırmayı kolaylaştırmak için küme rengi çoğunluk referans sınıfıyla eşleştirilir.
        siniflar, adetler = np.unique(gercek_etiketler[maske], return_counts=True)
        baskin_sinif = int(siniflar[np.argmax(adetler)])
        ax1.scatter(
            X_pca[maske, 0],
            X_pca[maske, 1],
            s=48,
            alpha=0.82,
            color=renkler[baskin_sinif % len(renkler)],
            edgecolors="#222222",
            linewidths=0.4,
            label=f"Küme {k} (n={int(np.sum(maske))})",
        )
    ax1.scatter(
        merkezler_pca[:, 0],
        merkezler_pca[:, 1],
        s=240,
        marker="X",
        color="#d62728",
        edgecolors="black",
        linewidths=1.2,
        zorder=5,
        label="Küme Merkezleri",
    )
    ax1.set_title("K-Means Kümeleme Sonucu (Gözetimsiz)", fontsize=12, fontweight="bold")
    ax1.set_xlabel(f"PCA Bileşen 1 (%{varyans_oranlari[0]:.1f} varyans)", fontsize=10)
    ax1.set_ylabel(f"PCA Bileşen 2 (%{varyans_oranlari[1]:.1f} varyans)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="best", frameon=True, fontsize=9)

    for sinif in np.unique(gercek_etiketler):
        maske = gercek_etiketler == sinif
        ax2.scatter(
            X_pca[maske, 0],
            X_pca[maske, 1],
            s=48,
            alpha=0.82,
            color=renkler[sinif % len(renkler)],
            edgecolors="#222222",
            linewidths=0.4,
            label=f"Referans Sınıf {sinif} (n={int(np.sum(maske))})",
        )
    ax2.set_title("Referans Sınıf Dağılımı (Yalnızca Doğrulama Amaçlı)", fontsize=12, fontweight="bold")
    ax2.set_xlabel(f"PCA Bileşen 1 (%{varyans_oranlari[0]:.1f} varyans)", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="best", frameon=True, fontsize=9)

    fig.suptitle(
        f"PCA Uzayında K-Means Küme Dağılımı (Açıklanan Toplam Varyans: %{sum(varyans_oranlari):.1f})",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return float(varyans_oranlari[0]), float(varyans_oranlari[1])


def kume_profilleri_ciz(
    profil_df: pd.DataFrame,
    kayit_yolu: Path,
) -> None:
    """Her kümenin özellik bazında standartlaştırılmış (z-skor) ortalamalarını ısı haritası ile gösterir."""
    veri = profil_df.to_numpy()
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    maks_mutlak = float(np.max(np.abs(veri)))
    im = ax.imshow(veri, cmap="RdBu_r", aspect="auto", vmin=-maks_mutlak, vmax=maks_mutlak)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Standartlaştırılmış Ortalama (z-skor)", fontsize=9)

    ax.set_xticks(np.arange(len(profil_df.columns)))
    ax.set_yticks(np.arange(len(profil_df.index)))
    ax.set_xticklabels(profil_df.columns, rotation=38, ha="right", fontsize=9)
    ax.set_yticklabels(profil_df.index, fontsize=10, fontweight="bold")

    for i in range(veri.shape[0]):
        for j in range(veri.shape[1]):
            deger = veri[i, j]
            renk = "white" if abs(deger) > maks_mutlak * 0.55 else "#1a1a1a"
            ax.text(j, i, f"{deger:.2f}", ha="center", va="center", color=renk, fontsize=8.5)

    ax.set_title("Küme Profilleri: Özellik Bazında Standartlaştırılmış Ortalamalar", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)


def yakinsama_grafigi_ciz(wcss_gecmisi: list[float], kayit_yolu: Path) -> None:
    """Sıfırdan K-Means algoritmasının iterasyon bazında WCSS azalışını çizer."""
    iterasyonlar = list(range(1, len(wcss_gecmisi) + 1))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(iterasyonlar, wcss_gecmisi, marker="o", linewidth=2.2, color="#9467bd")
    ax.set_title("BasitKMeans (NumPy) İterasyonlara Göre WCSS Yakınsaması", fontsize=12, fontweight="bold")
    ax.set_xlabel("İterasyon", fontsize=10)
    ax.set_ylabel("WCSS (Küme İçi Kareler Toplamı)", fontsize=10)
    ax.set_xticks(iterasyonlar)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 3. ANA CALISTIRMA AKISI
# =============================================================================

def main() -> None:
    print("=" * 72)
    print("BOLUM 1: WINE VERI SETI - KESIF VE OLCEKLENDIRME ANALIZI")
    print("=" * 72)
    veri_seti = load_wine(as_frame=True)
    X_df: pd.DataFrame = veri_seti.data
    y_referans: np.ndarray = veri_seti.target.to_numpy()

    print(f"Ornek sayisi       : {X_df.shape[0]}")
    print(f"Ozellik sayisi     : {X_df.shape[1]}")
    print(f"Eksik deger sayisi : {int(X_df.isna().sum().sum())}")
    print(
        f"Ozellik olcek araligi (ham veri): "
        f"min={X_df.min().min():.2f}, max={X_df.max().max():.2f}"
    )

    olcekleyici = StandardScaler()
    X_scaled = olcekleyici.fit_transform(X_df.to_numpy())

    # Olceklendirmenin etkisini gostermek icin ham ve olceklenmis veride K=3 karsilastirmasi.
    km_ham = KMeans(n_clusters=3, n_init=20, random_state=42).fit(X_df.to_numpy())
    km_olcekli = KMeans(n_clusters=3, n_init=20, random_state=42).fit(X_scaled)

    olcek_karsilastirma = pd.DataFrame([
        {
            "Veri_Durumu": "Ham Veri (Olceksiz)",
            "Silhouette": round(float(silhouette_score(X_df.to_numpy(), km_ham.labels_)), 4),
            "Adjusted_Rand_Index": round(float(adjusted_rand_score(y_referans, km_ham.labels_)), 4),
        },
        {
            "Veri_Durumu": "Standartlastirilmis Veri (StandardScaler)",
            "Silhouette": round(float(silhouette_score(X_scaled, km_olcekli.labels_)), 4),
            "Adjusted_Rand_Index": round(float(adjusted_rand_score(y_referans, km_olcekli.labels_)), 4),
        },
    ])
    print("\nOzellik Olceklendirmenin Kumeleme Kalitesine Etkisi (K=3):")
    print(olcek_karsilastirma.to_string(index=False))

    print("\n" + "=" * 72)
    print("BOLUM 2: OPTIMAL KUME SAYISININ (K) BELIRLENMESI (ELBOW & SILHOUETTE)")
    print("=" * 72)
    k_degerleri = list(range(2, 11))
    wcss_listesi: list[float] = []
    silhouette_listesi: list[float] = []
    ch_listesi: list[float] = []

    for k in k_degerleri:
        model = KMeans(n_clusters=k, n_init=20, random_state=42)
        etiketler = model.fit_predict(X_scaled)
        wcss_listesi.append(float(model.inertia_))
        silhouette_listesi.append(float(silhouette_score(X_scaled, etiketler)))
        ch_listesi.append(float(calinski_harabasz_score(X_scaled, etiketler)))

    k_ozet_df = pd.DataFrame({
        "K": k_degerleri,
        "WCSS_Inertia": [round(v, 2) for v in wcss_listesi],
        "Silhouette_Skoru": [round(v, 4) for v in silhouette_listesi],
        "Calinski_Harabasz": [round(v, 2) for v in ch_listesi],
    })
    print(k_ozet_df.to_string(index=False))

    secilen_k = k_degerleri[int(np.argmax(silhouette_listesi))]
    print(f"\nSilhouette ve Dirsek analizine gore optimal kume sayisi: K = {secilen_k}")

    print("\n" + "=" * 72)
    print("BOLUM 3: SIFIRDAN NUMPY K-MEANS vs SCIKIT-LEARN KMEANS")
    print("=" * 72)
    sifirdan_km = BasitKMeans(n_clusters=secilen_k, max_iter=300, tol=1e-4, random_state=42)
    sifirdan_km.fit(X_scaled)

    sklearn_km = KMeans(n_clusters=secilen_k, n_init=20, random_state=42)
    sklearn_km.fit(X_scaled)

    assert sifirdan_km.labels_ is not None
    karsilastirma_df = pd.DataFrame([
        {
            "Model": "BasitKMeans (NumPy, K-Means++)",
            "Iterasyon": sifirdan_km.n_iter_,
            "WCSS_Inertia": round(sifirdan_km.inertia_, 2),
            "Silhouette": round(float(silhouette_score(X_scaled, sifirdan_km.labels_)), 4),
            "Calinski_Harabasz": round(float(calinski_harabasz_score(X_scaled, sifirdan_km.labels_)), 2),
            "ARI_Referans": round(float(adjusted_rand_score(y_referans, sifirdan_km.labels_)), 4),
        },
        {
            "Model": "Scikit-Learn KMeans (n_init=20)",
            "Iterasyon": int(sklearn_km.n_iter_),
            "WCSS_Inertia": round(float(sklearn_km.inertia_), 2),
            "Silhouette": round(float(silhouette_score(X_scaled, sklearn_km.labels_)), 4),
            "Calinski_Harabasz": round(float(calinski_harabasz_score(X_scaled, sklearn_km.labels_)), 2),
            "ARI_Referans": round(float(adjusted_rand_score(y_referans, sklearn_km.labels_)), 4),
        },
    ])
    print(karsilastirma_df.to_string(index=False))

    print("\n" + "=" * 72)
    print("BOLUM 4: KUME PROFILLEME (STANDARTLASTIRILMIS ORTALAMALAR)")
    print("=" * 72)
    olcekli_df = pd.DataFrame(X_scaled, columns=X_df.columns)
    olcekli_df["Kume"] = sklearn_km.labels_
    profil_df = olcekli_df.groupby("Kume").mean()
    profil_df.index = [f"Küme {i} (n={int(np.sum(sklearn_km.labels_ == i))})" for i in profil_df.index]
    print(profil_df.round(2).to_string())

    # Gorsellerin olusturulmasi
    elbow_ve_silhouette_ciz(
        k_degerleri,
        wcss_listesi,
        silhouette_listesi,
        secilen_k,
        CIKTI_DIZINI / "elbow_ve_silhouette.png",
    )
    pca_kume_gorsellestir(
        X_scaled,
        sklearn_km.labels_,
        sklearn_km.cluster_centers_,
        y_referans,
        CIKTI_DIZINI / "kume_gorsellestirme.png",
    )
    kume_profilleri_ciz(profil_df, CIKTI_DIZINI / "kume_profilleri.png")
    yakinsama_grafigi_ciz(sifirdan_km.wcss_gecmisi_, CIKTI_DIZINI / "yakinsama_grafigi.png")
    print(f"\nGorseller '{CIKTI_DIZINI.name}/' dizinine kaydedildi.")


if __name__ == "__main__":
    main()
