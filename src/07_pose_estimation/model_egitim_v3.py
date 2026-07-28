"""V3 model eğitimi + VİDEO BAZLI dürüst doğrulama.

Kare bölmesi yerine leave-one-video-out: her turda BİR video komple
dışarıda tutulur, kalanlarla eğitilip o videoda test edilir. Ardışık-kare
sızıntısı imkânsızdır -> buradaki skorlar gerçek genellemeyi ölçer.

Son model tüm eğitim videolarıyla eğitilip kaydedilir:
  results/07_pose_estimation/eylem_modeli_v3.pkl
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import LeaveOneGroupOut

csv_yolu = "results/07_pose_estimation/eylem_veriseti_v3.csv"
kayit_yolu = "results/07_pose_estimation/eylem_modeli_v3.pkl"

df = pd.read_csv(csv_yolu, header=None)
X = df.iloc[:, :-2].values
y = df.iloc[:, -2].values.astype(int)
video = df.iloc[:, -1].values

print("Etiket dağılımı:", pd.Series(y).value_counts().to_dict())
print("\n=== VİDEO BAZLI DOĞRULAMA (leave-one-video-out) ===")

logo = LeaveOneGroupOut()
tum_gercek, tum_tahmin = [], []
for tr_idx, te_idx in logo.split(X, y, groups=video):
    v = video[te_idx][0]
    m = RandomForestClassifier(n_estimators=100, random_state=42)
    m.fit(X[tr_idx], y[tr_idx])
    p = m.predict(X[te_idx])
    acc = accuracy_score(y[te_idx], p)
    print(f"  dışarıda: {v:14s} -> accuracy %{acc*100:5.1f} "
          f"({len(te_idx)} örnek, gerçek etiket: {y[te_idx][0]})")
    tum_gercek.append(y[te_idx])
    tum_tahmin.append(p)

yg = np.concatenate(tum_gercek)
yp = np.concatenate(tum_tahmin)
print("\n=== TOPLAM (tüm videolar dışarıdayken) ===")
print(f"Genel accuracy: %{accuracy_score(yg, yp)*100:.2f}")
print(classification_report(yg, yp,
                            target_names=["Oturuyor(0)", "Ayakta(1)"],
                            zero_division=0))

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)
joblib.dump(model, kayit_yolu)
print(f"V3 model kaydedildi: {kayit_yolu}")
