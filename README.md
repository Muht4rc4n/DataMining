# Veri Madenciliği Algoritmaları Uygulamaları

Bu depo, veri madenciliğinin iki temel öğrenme paradigmasını temsil eden **Karar Ağaçları (Gözetimli Öğrenme / Sınıflandırma)** ve **K-Means (Gözetimsiz Öğrenme / Kümeleme)** algoritmalarının matematiksel temellerini, sıfırdan NumPy uygulamalarını ve Scikit-Learn karşılaştırmalarını içerir.

Her algoritma için hem doğrudan çalıştırılabilir Python betiği (`.py`) hem de çalıştırılmış çıktıları ve grafikleri barındıran Jupyter Notebook (`.ipynb`) sunulmaktadır.

---

## Proje Yapısı

```text
.
├── 01_karar_agaclari/
│   ├── karar_agaci_siniflandirma.ipynb
│   ├── karar_agaci_siniflandirma.py
│   └── outputs/
│       ├── derinlik_analizi.png
│       ├── karar_agaci_yapisi.png
│       ├── karisiklik_matrisi.png
│       └── ozellik_onemleri.png
├── 02_kmeans_kumeleme/
│   ├── kmeans_kumeleme.ipynb
│   ├── kmeans_kumeleme.py
│   └── outputs/
│       ├── elbow_ve_silhouette.png
│       ├── kume_gorsellestirme.png
│       ├── kume_profilleri.png
│       └── yakinsama_grafigi.png
├── requirements.txt
└── README.md
```

---

## Kurulum ve Çalıştırma

### 1. Bağımlılıkların Yüklenmesi

```bash
pip install -r requirements.txt
```

### 2. Betiklerin Çalıştırılması

```bash
python 01_karar_agaclari/karar_agaci_siniflandirma.py
python 02_kmeans_kumeleme/kmeans_kumeleme.py
```

Tüm veri setleri `scikit-learn` içerisinden doğrudan yüklenmektedir; harici veri dosyası indirmeye gerek yoktur.

---

## 1. Karar Ağaçları ile Sınıflandırma (`01_karar_agaclari`)

### Yöntem ve Kapsam
- **Saflık Ölçütleri:** Shannon Entropisi ($H(S) = -\sum p_i \log_2 p_i$), Bilgi Kazancı (Information Gain) ve Gini İndeksi ($\text{Gini}(S) = 1 - \sum p_i^2$) fonksiyonları sıfırdan uygulanmıştır.
- **Kategorik Örnek (ID3):** 14 kayıtlık kategorik veri tablosu üzerinde her özniteliğin bilgi kazancı hesaplanarak kök düğüm seçimi gösterilmiştir.
- **Sıfırdan Sınıflandırıcı:** Sayısal veriler üzerinde ikili bölünme yapan `BasitKararAgaci` sınıfı (`gini` ve `entropy` destekli) NumPy ile geliştirilmiştir.
- **Veri Seti:** Wisconsin Meme Kanseri Tanı Veri Seti (569 örnek, 30 sayısal öznitelik, 2 sınıf: Kötü Huylu / İyi Huylu).
- **Doğrulama:** %80 eğitim / %20 test ayrımı (`stratify=y`), 5-katlı çapraz doğrulama (`StratifiedKFold`) ve `max_depth = 1..10` aralığında budama (pruning) analizi yapılmıştır.

### Temel Bulgular

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| `BasitKararAgaci` (NumPy, `entropy`, `max_depth=3`) | 0.9474 | 0.9459 | 0.9722 | 0.9589 |
| `DecisionTreeClassifier` (Scikit-Learn, `entropy`, `max_depth=3`) | 0.9474 | 0.9459 | 0.9722 | 0.9589 |

- Ağaç derinliği 5'in üzerine çıktığında eğitim doğruluğu %100'e ulaşırken test doğruluğu %91.23'e düşmekte, yani aşırı öğrenme (overfitting) gözlemlenmektedir.
- 5-katlı çapraz doğrulama ile seçilen `max_depth=3` ve `entropy` konfigürasyonu, 30 öznitelik arasından yalnızca 6 öznitelik kullanarak %94.74 test doğruluğu sağlamıştır.

![Karar Ağacı Derinlik Analizi](01_karar_agaclari/outputs/derinlik_analizi.png)

![Karar Ağacı Yapısı](01_karar_agaclari/outputs/karar_agaci_yapisi.png)

---

## 2. K-Means Algoritması ile Kümeleme (`02_kmeans_kumeleme`)

### Yöntem ve Kapsam
- **Sıfırdan K-Means:** Öklid uzaklığı matrisi, K-Means++ başlangıç merkezi seçimi, atama/güncelleme döngüsü ve iterasyon bazında WCSS (Inertia) kaydı `BasitKMeans` sınıfında NumPy ile uygulanmıştır.
- **Veri Seti:** Wine Veri Seti (178 örnek, 13 kimyasal öznitelik). Sınıf etiketleri eğitim sürecinde gizli tutulmuş, yalnızca harici doğrulama (Adjusted Rand Index) için referans olarak kullanılmıştır.
- **Ölçeklendirme Analizi:** `StandardScaler` öncesi ve sonrası kümeleme kalitesi nicel olarak karşılaştırılmıştır.
- **Optimal $K$ Seçimi:** $K = 2..10$ aralığında Dirsek (Elbow / WCSS), Silhouette Skoru ve Calinski-Harabasz İndeksi değerlendirilmiştir.

### Özellik Ölçeklendirmenin Etkisi ($K = 3$)

| Veri Durumu | Silhouette Skoru | Adjusted Rand Index (ARI) |
| :--- | :---: | :---: |
| Ham Veri (Ölçeksiz) | 0.5711 | 0.3711 |
| Standartlaştırılmış Veri (`StandardScaler`) | 0.2849 | **0.8975** |

### Model Karşılaştırması ($K = 3$, Standartlaştırılmış Veri)

| Model | İterasyon | WCSS (Inertia) | Silhouette | Calinski-Harabasz | ARI (Referans) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BasitKMeans` (NumPy, K-Means++) | 3 | 1277.93 | 0.2849 | 70.94 | 0.8975 |
| `KMeans` (Scikit-Learn, `n_init=20`) | 7 | 1277.93 | 0.2849 | 70.94 | 0.8975 |

- Dirsek grafiğindeki kırılım, maksimum Silhouette skoru (`0.2849`) ve maksimum Calinski-Harabasz skoru (`70.94`) tutarlı biçimde $K = 3$ küme sayısını işaret etmektedir.
- Sıfırdan NumPy uygulaması ile Scikit-Learn `KMeans` birebir aynı küme içi hata (WCSS = `1277.93`) ve kümeleme kalitesine ulaşmıştır.

![Dirsek ve Silhouette Analizi](02_kmeans_kumeleme/outputs/elbow_ve_silhouette.png)

![PCA Küme Görselleştirme](02_kmeans_kumeleme/outputs/kume_gorsellestirme.png)

![Küme Profilleri](02_kmeans_kumeleme/outputs/kume_profilleri.png)

---

## Kaynakça

1. Erden, C. *Python ile Veri Madenciliği* (2. Baskı). Kodlab Yayıncılık.
2. Quinlan, J. R. (1986). Induction of Decision Trees. *Machine Learning*, 1(1), 81–106.
3. Arthur, D., & Vassilvitskii, S. (2007). k-means++: The Advantages of Careful Seeding. *SODA '07*, 1027–1035.
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
