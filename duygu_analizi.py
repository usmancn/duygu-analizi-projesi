"""
============================================================
  E-TİCARETTE SAHTE YORUM TESPİTİ  –  DUYGU ANALİZİ MODELİ
  Geleneksel Makine Öğrenmesi (Scikit-Learn)

  VERİ SETİ KAYNAĞI:
    Amazon Polarity Dataset
    McAuley & Leskovec, Stanford (2013)
    Hugging Face Hub: fancyzhx/amazon_polarity
    ~35 milyon gerçek Amazon ürün yorumu içerir.
    Bu çalışmada eğitim için 4.000, test için 1.000
    örnek rastgele örnekleme ile kullanılmaktadır.

  Adımlar:
    1. Veri Setini İndirme ve Hazırlama
    2. Veri Ön İşleme (Metin Temizliği)
    3. Vektörleştirme (Özellik Çıkarımı)
    4. Model Seçimi ve Eğitimi
    5. Model Testi ve Performans Değerlendirmesi
============================================================
"""

# ───────────────────────────────────────────────────────────
# Gerekli kütüphanelerin import edilmesi
# ───────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings("ignore")

import nltk
from nltk.corpus import stopwords

from datasets import load_dataset

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score, recall_score, f1_score
)

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# NLTK İngilizce stopwords
nltk.download("stopwords", quiet=True)

# ─────────────────────────────────────────────────────────────────────────────
# ADIM 1 – VERİ SETİNİ İNDİRME VE HAZIRLAMA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("ADIM 1: VERİ SETİNİ İNDİRME VE HAZIRLAMA")
print("=" * 65)

print("""
📦 Veri Seti: Amazon Polarity Dataset
   Kaynak   : Hugging Face Hub (fancyzhx/amazon_polarity)
   Atıf     : McAuley & Leskovec, ACM WWW 2013
   İçerik   : Gerçek Amazon ürün yorumları
   Toplam   : ~35 milyon yorum (etiketli)
   Kullanım : 4.000 eğitim + 1.000 test örneği
              (rastgele örnekleme ile)
""")

print("⬇  Veri seti Hugging Face'den indiriliyor...")

# Streaming modda sadece ihtiyaç duyulan kısmı çek
dataset = load_dataset("fancyzhx/amazon_polarity", split="train", streaming=True)

SINIF_BASI = 2500     # Her sınıftan 2500 → toplam 5000 örnek

# Her iki sınıftan yeterince örnek toplanana kadar stream et
olumlu_kayit, olumsuz_kayit = [], []
for ornek in dataset:
    etiket = ornek["label"]
    if etiket == 1 and len(olumlu_kayit) < SINIF_BASI:
        olumlu_kayit.append({"yorum": ornek["content"], "etiket": 1})
    elif etiket == 0 and len(olumsuz_kayit) < SINIF_BASI:
        olumsuz_kayit.append({"yorum": ornek["content"], "etiket": 0})
    if len(olumlu_kayit) >= SINIF_BASI and len(olumsuz_kayit) >= SINIF_BASI:
        break

df = pd.concat([
    pd.DataFrame(olumlu_kayit),
    pd.DataFrame(olumsuz_kayit)
]).sample(frac=1, random_state=42).reset_index(drop=True)

# Temiz CSV olarak kaydet (arşiv amaçlı)
df.to_csv("amazon_yorumlari.csv", index=False, encoding="utf-8")
print(f"\n✅ Veri seti indirildi ve 'amazon_yorumlari.csv' olarak kaydedildi.")

print(f"\n📂 Toplam kayıt sayısı  : {len(df)}")
print(f"📋 Sütunlar             : {list(df.columns)}")
print(f"\n📊 Etiket Dağılımı:")
print(df["etiket"].value_counts().rename({1: "Olumlu (1)", 0: "Olumsuz (0)"}))

print("\n🔍 İlk 5 kayıt:")
print(df[["yorum", "etiket"]].head())

# ── Eğitim / Test Bölünmesi (%80 eğitim – %20 test) ──────────────────────
X = df["yorum"]
y = df["etiket"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\n✅ Eğitim seti boyutu : {len(X_train)} örnek (%80)")
print(f"✅ Test seti boyutu   : {len(X_test)} örnek (%20)")

# ─────────────────────────────────────────────────────────────────────────────
# ADIM 2 – VERİ ÖN İŞLEME (METİN TEMİZLİĞİ)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("ADIM 2: VERİ ÖN İŞLEME (METİN TEMİZLİĞİ)")
print("=" * 65)

en_stopwords = set(stopwords.words("english"))

def metni_temizle(metin: str) -> str:
    """
    Ham Amazon yorumunu modele hazırlamak için temizler:
    1. Küçük harfe çevirme
    2. HTML tag'larını kaldırma (<br />, <b> vs.)
    3. Noktalama ve özel karakterleri kaldırma
    4. Rakamları kaldırma
    5. İngilizce stopword'leri filtreleme
    6. Kısa token'ları atma (≤2 karakter)
    """
    metin = str(metin).lower()
    metin = re.sub(r"<[^>]+>", " ", metin)         # HTML tag temizle
    metin = re.sub(r"[^\w\s]", " ", metin)          # Noktalama
    metin = re.sub(r"\d+", " ", metin)              # Rakamlar
    kelimeler = metin.split()
    kelimeler = [k for k in kelimeler
                 if k not in en_stopwords and len(k) > 2]
    return " ".join(kelimeler)

X_train_temiz = X_train.apply(metni_temizle)
X_test_temiz  = X_test.apply(metni_temizle)

ornek_idx = X_train.index[0]
print(f"\n📌 Temizleme Örneği:")
print(f"  Orijinal   : {X_train.loc[ornek_idx][:120]}...")
print(f"  Temizlenmiş: {X_train_temiz.loc[ornek_idx][:120]}...")
print(f"\n✅ Eğitim seti temizlendi → {len(X_train_temiz)} metin")
print(f"✅ Test seti temizlendi   → {len(X_test_temiz)} metin")

# ─────────────────────────────────────────────────────────────────────────────
# ADIM 3 – VEKTÖRLEŞTİRME (ÖZELLİK ÇIKARIMI)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("ADIM 3: VEKTÖRLEŞTİRME (ÖZELLİK ÇIKARIMI)")
print("=" * 65)

cv = CountVectorizer(max_features=10000)
X_train_cv = cv.fit_transform(X_train_temiz)
X_test_cv  = cv.transform(X_test_temiz)
print(f"\n📦 CountVectorizer (BoW)  Eğitim: {X_train_cv.shape} | Test: {X_test_cv.shape}")

tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train_temiz)
X_test_tfidf  = tfidf.transform(X_test_temiz)
print(f"📦 TF-IDF Vectorizer       Eğitim: {X_train_tfidf.shape} | Test: {X_test_tfidf.shape}")
print("\n✅ Metinler sayısal vektörlere dönüştürüldü.")

# ─────────────────────────────────────────────────────────────────────────────
# ADIM 4 – MODEL SEÇİMİ VE EĞİTİMİ
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("ADIM 4: MODEL SEÇİMİ VE EĞİTİMİ")
print("=" * 65)

print("""
3 algoritma × 2 vektörizer = 6 model eğitilecek:
  ① Naive Bayes (MultinomialNB)   – Kelime frekanslarıyla olasılık
  ② Lojistik Regresyon            – Lineer karar sınırı
  ③ Destek Vektör Makinesi (SVM)  – Maksimum marjin hiper-düzlemi
""")

modeller = {
    "Naive Bayes (BoW)":           (MultinomialNB(),                    X_train_cv,    X_test_cv),
    "Naive Bayes (TF-IDF)":        (MultinomialNB(),                    X_train_tfidf, X_test_tfidf),
    "Lojistik Regresyon (BoW)":    (LogisticRegression(max_iter=1000),  X_train_cv,    X_test_cv),
    "Lojistik Regresyon (TF-IDF)": (LogisticRegression(max_iter=1000),  X_train_tfidf, X_test_tfidf),
    "SVM (BoW)":                   (LinearSVC(max_iter=3000),           X_train_cv,    X_test_cv),
    "SVM (TF-IDF)":                (LinearSVC(max_iter=3000),           X_train_tfidf, X_test_tfidf),
}

sonuclar = {}
for isim, (model, X_tr, X_te) in modeller.items():
    model.fit(X_tr, y_train)
    tahminler = model.predict(X_te)
    acc = accuracy_score(y_test, tahminler)
    sonuclar[isim] = {"model": model, "tahminler": tahminler, "accuracy": acc}
    print(f"  ✔ {isim:40s} →  Doğruluk: {acc:.4f}  ({acc*100:.2f}%)")

print("\n✅ Tüm modeller eğitildi ve test tahminleri yapıldı.")

# ─────────────────────────────────────────────────────────────────────────────
# ADIM 5 – MODEL TESTİ VE PERFORMANS DEĞERLENDİRMESİ
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("ADIM 5: MODEL TESTİ VE PERFORMANS DEĞERLENDİRMESİ")
print("=" * 65)

en_iyi_isim = max(sonuclar, key=lambda k: sonuclar[k]["accuracy"])
en_iyi_tahm = sonuclar[en_iyi_isim]["tahminler"]

print(f"\n🏆 En iyi model: {en_iyi_isim}")
print(f"   Doğruluk: {sonuclar[en_iyi_isim]['accuracy']*100:.2f}%")

print("\n📊 TÜM MODELLERİN KARŞILAŞTIRMASI:")
print("-" * 55)
print(f"{'Model':<40} {'Doğruluk':>10}")
print("-" * 55)
for isim, veri in sorted(sonuclar.items(), key=lambda x: x[1]["accuracy"], reverse=True):
    star = " ⭐" if isim == en_iyi_isim else ""
    print(f"{isim:<40} {veri['accuracy']*100:>9.2f}%{star}")
print("-" * 55)

print(f"\n📋 EN İYİ MODEL – Detaylı Sınıflandırma Raporu:")
print("-" * 55)
print(classification_report(y_test, en_iyi_tahm,
                             target_names=["Olumsuz (0)", "Olumlu (1)"]))

cm = confusion_matrix(y_test, en_iyi_tahm)
print("🔲 Karışıklık Matrisi:")
print(f"        Tahmin Olumsuz  Tahmin Olumlu")
print(f"Gerçek Olumsuz     {cm[0,0]:>5}          {cm[0,1]:>5}")
print(f"Gerçek Olumlu      {cm[1,0]:>5}          {cm[1,1]:>5}")
print(f"\n  TP={cm[1,1]}  TN={cm[0,0]}  FP={cm[0,1]}  FN={cm[1,0]}")

# ─────────────────────────────────────────────────────────────────────────────
# GÖRSEL ÇIKTILAR
# ─────────────────────────────────────────────────────────────────────────────
print("\n📈 Görseller oluşturuluyor...")

plt.style.use("seaborn-v0_8-darkgrid")
fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor("#0f0f1a")

# ── 1: Etiket Dağılımı ──────────────────────────────────────────────────────
ax1 = fig.add_subplot(2, 3, 1)
sinif_say = df["etiket"].value_counts()
wedges, texts, autotexts = ax1.pie(
    sinif_say, labels=["Olumsuz", "Olumlu"],
    autopct="%1.1f%%", colors=["#ef4444","#22c55e"],
    explode=[0.05,0.05], startangle=90,
    wedgeprops={"edgecolor":"#0f0f1a","linewidth":2}
)
for t in texts + autotexts:
    t.set_color("white"); t.set_fontsize(12)
ax1.set_title("Etiket Dağılımı\n(Amazon Polarity)", color="white",
              fontsize=12, fontweight="bold")
ax1.set_facecolor("#0f0f1a")

# ── 2: Model Doğruluk Karşılaştırması ─────────────────────────────────────
ax2 = fig.add_subplot(2, 3, 2)
ax2.set_facecolor("#1a1a2e")
isimler  = list(sonuclar.keys())
dogruluk = [sonuclar[i]["accuracy"]*100 for i in isimler]
renkler_bar = ["#22c55e" if i == en_iyi_isim else "#6366f1" for i in isimler]
bars = ax2.barh(isimler, dogruluk, color=renkler_bar, edgecolor="#0f0f1a", height=0.6)
for bar, val in zip(bars, dogruluk):
    ax2.text(val-0.5, bar.get_y()+bar.get_height()/2,
             f"{val:.1f}%", va="center", ha="right", color="white",
             fontsize=9, fontweight="bold")
min_val = min(dogruluk)
ax2.set_xlim(min_val - 5, 105)
ax2.set_xlabel("Doğruluk (%)", color="#a1a1aa", fontsize=10)
ax2.set_title("Model Doğruluk Karşılaştırması", color="white",
              fontsize=12, fontweight="bold")
ax2.tick_params(colors="white", labelsize=8)
ax2.spines[["top","right","left","bottom"]].set_color("#2a2a4a")
yeşil = mpatches.Patch(color="#22c55e", label="En iyi model")
mavi  = mpatches.Patch(color="#6366f1", label="Diğer modeller")
ax2.legend(handles=[yeşil, mavi], facecolor="#1a1a2e", edgecolor="#2a2a4a",
           labelcolor="white", fontsize=8, loc="lower right")

# ── 3: Confusion Matrix (En iyi model) ────────────────────────────────────
ax3 = fig.add_subplot(2, 3, 3)
ax3.set_facecolor("#1a1a2e")
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Olumsuz","Olumlu"],
            yticklabels=["Olumsuz","Olumlu"],
            linewidths=2, linecolor="#0f0f1a",
            cbar_kws={"shrink":0.8}, ax=ax3,
            annot_kws={"size":15,"weight":"bold","color":"white"})
ax3.set_title(f"Karışıklık Matrisi\n({en_iyi_isim})",
              color="white", fontsize=10, fontweight="bold")
ax3.set_xlabel("Tahmin Edilen", color="#a1a1aa")
ax3.set_ylabel("Gerçek Değer",  color="#a1a1aa")
ax3.tick_params(colors="white")

# ── 4: En sık kelimeler – Olumlu ──────────────────────────────────────────
ax4 = fig.add_subplot(2, 3, 4)
ax4.set_facecolor("#1a1a2e")
olumlu_k = pd.Series(" ".join(X_train_temiz[y_train==1]).split()).value_counts().head(12)
ax4.barh(olumlu_k.index[::-1], olumlu_k.values[::-1], color="#22c55e", edgecolor="#0f0f1a")
ax4.set_title("Olumlu Yorumlarda\nEn Sık Kelimeler", color="white",
              fontsize=11, fontweight="bold")
ax4.tick_params(colors="white", labelsize=9)
ax4.spines[["top","right","left","bottom"]].set_color("#2a2a4a")
ax4.set_xlabel("Frekans", color="#a1a1aa")

# ── 5: En sık kelimeler – Olumsuz ─────────────────────────────────────────
ax5 = fig.add_subplot(2, 3, 5)
ax5.set_facecolor("#1a1a2e")
olumsuz_k = pd.Series(" ".join(X_train_temiz[y_train==0]).split()).value_counts().head(12)
ax5.barh(olumsuz_k.index[::-1], olumsuz_k.values[::-1], color="#ef4444", edgecolor="#0f0f1a")
ax5.set_title("Olumsuz Yorumlarda\nEn Sık Kelimeler", color="white",
              fontsize=11, fontweight="bold")
ax5.tick_params(colors="white", labelsize=9)
ax5.spines[["top","right","left","bottom"]].set_color("#2a2a4a")
ax5.set_xlabel("Frekans", color="#a1a1aa")

# ── 6: Precision / Recall / F1 karşılaştırması ────────────────────────────
ax6 = fig.add_subplot(2, 3, 6)
ax6.set_facecolor("#1a1a2e")
metrik_veriler = {
    isim: {
        "Precision": precision_score(y_test, v["tahminler"], zero_division=0),
        "Recall":    recall_score(y_test, v["tahminler"], zero_division=0),
        "F1-Score":  f1_score(y_test, v["tahminler"], zero_division=0),
    }
    for isim, v in sonuclar.items()
}
metrik_df = pd.DataFrame(metrik_veriler).T
x = np.arange(len(metrik_df)); g = 0.25
ax6.bar(x-g, metrik_df["Precision"], g, color="#6366f1", label="Precision")
ax6.bar(x,   metrik_df["Recall"],    g, color="#f59e0b", label="Recall")
ax6.bar(x+g, metrik_df["F1-Score"],  g, color="#22c55e", label="F1-Score")
ax6.set_xticks(x)
ax6.set_xticklabels(["NB\n(BoW)","NB\n(TF)","LR\n(BoW)","LR\n(TF)","SVM\n(BoW)","SVM\n(TF)"],
                    color="white", fontsize=8)
ax6.set_ylim(0, 1.1)
ax6.set_title("Precision / Recall / F1-Score\nKarşılaştırması", color="white",
              fontsize=11, fontweight="bold")
ax6.tick_params(colors="white")
ax6.spines[["top","right","left","bottom"]].set_color("#2a2a4a")
ax6.legend(facecolor="#1a1a2e", edgecolor="#2a2a4a", labelcolor="white", fontsize=9)
ax6.set_ylabel("Skor", color="#a1a1aa")

fig.suptitle(
    "E-Ticarette Sahte Yorum Tespiti – Duygu Analizi\n"
    "Amazon Polarity Dataset | Scikit-Learn | Geleneksel Makine Öğrenmesi",
    fontsize=14, fontweight="bold", color="white", y=1.01
)

plt.tight_layout(pad=2.5)
plt.savefig("duygu_analizi_sonuclari.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
print("✅ Grafik kaydedildi → duygu_analizi_sonuclari.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# METRİKLERİN TABLO OLARAK PNG'YE KAYDEDİLMESİ
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("METRİKLER TABLOSU (PNG OLUŞTURULUYOR)")
print("=" * 65)

# Doğruluk (Accuracy) değerini de tabloya ekleyelim
metrik_df["Accuracy"] = [sonuclar[isim]["accuracy"] for isim in metrik_df.index]

# Sütunları düzenle
metrik_df = metrik_df[["Accuracy", "Precision", "Recall", "F1-Score"]]

# Değerleri % formatına (string) çevir
gorsel_df = metrik_df.copy()
for col in gorsel_df.columns:
    gorsel_df[col] = gorsel_df[col].apply(lambda x: f"%{x*100:.2f}")

fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')
ax.axis('tight')

# Tabloyu çiz
table = ax.table(cellText=gorsel_df.values,
                 rowLabels=gorsel_df.index,
                 colLabels=gorsel_df.columns,
                 cellLoc='center',
                 loc='center')

# Tablo stili
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 2)

for (row, col), cell in table.get_celld().items():
    if row == 0 or col == -1:
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#1a1a2e')
    else:
        cell.set_facecolor('#f3f4f6')

plt.title("Model Performans Metrikleri", pad=20, fontweight="bold", fontsize=14)
plt.tight_layout()
plt.savefig("model_metrikleri.png", dpi=200, bbox_inches="tight")
plt.close()

print("\n✅ Metrikler tablo görseli olarak kaydedildi → model_metrikleri.png")

# ─────────────────────────────────────────────────────────────────────────────
# BONUS – YENİ YORUMLAR ÜZERİNDE TAHMİN (Proje Senaryosu)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("BONUS: PROJE SENARYOSU – YENİ YORUMLARDA TAHMİN")
print("=" * 65)

if "TF-IDF" in en_iyi_isim:
    best_model = sonuclar[en_iyi_isim]["model"]
    best_vec   = tfidf
else:
    best_model = sonuclar[en_iyi_isim]["model"]
    best_vec   = cv

test_yorumlar = [
    "Absolutely amazing product! Best purchase of my life!!!",
    "Terrible quality, broke after one day. Complete waste of money.",
    "Good product overall, battery life could be better though.",
    "Fast shipping, product exactly as described. Happy with it.",
    "PERFECT PERFECT PERFECT!!! Best thing I ever bought!!! 5 stars!!!",
]

sonuc_listesi = []
print(f"\n  Kullanılan Model: {en_iyi_isim}\n")
for yorum in test_yorumlar:
    temiz  = metni_temizle(yorum)
    vektor = best_vec.transform([temiz])
    tahmin = best_model.predict(vektor)[0]
    etiket = "✅ OLUMLU" if tahmin == 1 else "❌ OLUMSUZ"
    
    # Konsola yazdır
    print(f"  Yorum : {yorum[:65]!r}")
    print(f"  Sonuç : {etiket}\n")
    
    # Tablo için listeye ekle
    # Tabloya sığması için yorumu kısaltalım
    kisaltilmis_yorum = yorum[:60] + "..." if len(yorum) > 60 else yorum
    sonuc_listesi.append({"Yorum Metni": kisaltilmis_yorum, "Tahmin": etiket})

# ── Sonuçları PNG Tablo Olarak Kaydetme ──
bonus_df = pd.DataFrame(sonuc_listesi)

fig, ax = plt.subplots(figsize=(12, 3))
ax.axis('off')
ax.axis('tight')

table_bonus = ax.table(cellText=bonus_df.values,
                       colLabels=bonus_df.columns,
                       cellLoc='left',
                       loc='center')

table_bonus.auto_set_font_size(False)
table_bonus.set_fontsize(11)
table_bonus.scale(1.2, 2.5)

for (row, col), cell in table_bonus.get_celld().items():
    if row == 0:
        cell.set_text_props(weight='bold', color='white', ha='center')
        cell.set_facecolor('#1a1a2e')
    else:
        # Sonuca göre renk ver
        if col == 1:
            tahmin_metni = bonus_df.iloc[row-1]["Tahmin"]
            if "OLUMLU" in tahmin_metni:
                cell.set_facecolor('#dcfce7') # Açık yeşil
                cell.set_text_props(color='#166534', weight='bold', ha='center')
            else:
                cell.set_facecolor('#fee2e2') # Açık kırmızı
                cell.set_text_props(color='#991b1b', weight='bold', ha='center')
        else:
            cell.set_facecolor('#f3f4f6')

plt.title(f"Bonus Senaryo Tahminleri\n(Model: {en_iyi_isim})", pad=20, fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig("bonus_senaryo.png", dpi=200, bbox_inches="tight")
plt.close()

print("✅ Bonus senaryo tahminleri tablo görseli olarak kaydedildi → bonus_senaryo.png")

print("=" * 65)
print("TÜM ADIMLAR BAŞARIYLA TAMAMLANDI")
print("=" * 65)
