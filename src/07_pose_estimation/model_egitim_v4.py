"""V4 eğitimi = v3 + ÖRTÜLME AUGMENTATION'I + dengeli sınıf ağırlığı.

Augmentation: her eğitim örneğinin bir kopyası, bacak özellikleri
"görünmüyor" (sentinel) işaretlenmiş ve kutu oranı kısaltılmış halde
sete eklenir. Böylece model "bacakları sandalye/masa arkasında kalan
insan" durumunu eğitimde görür — test videolarındaki ana başarısızlık
modu buydu.

Doğrulama yine video bazlı (leave-one-video-out). Model:
  results/07_pose_estimation/eylem_modeli_v4.pkl
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import LeaveOneGroupOut

import sys
sys.path.append("src/07_pose_estimation")
from ozellik import ACI_IDX, BACAK_IDX, ORAN_IDX, SENTINEL

csv_yolu = "results/07_pose_estimation/eylem_veriseti_v4.csv"
kayit_yolu = "results/07_pose_estimation/eylem_modeli_v4.pkl"

df = pd.read_csv(csv_yolu, header=None)
X = df.iloc[:, :-2].values.astype(float)
y = df.iloc[:, -2].values.astype(int)
video = df.iloc[:, -1].values


def ortulme_kopyasi(Xb, rng):
    """Bacak özellikleri gizlenmiş kopya üretir (örtülme simülasyonu)."""
    Xa = Xb.copy()
    Xa[:, BACAK_IDX] = SENTINEL
    Xa[:, ACI_IDX] = -1.0
    # üst gövde kutusu daha bodur görünür: oranı rastgele kısalt
    Xa[:, ORAN_IDX] = Xb[:, ORAN_IDX] * rng.uniform(0.45, 0.75, len(Xb))
    return Xa


def egit(Xtr, ytr):
    rng = np.random.default_rng(42)
    Xa = ortulme_kopyasi(Xtr, rng)
    Xg = np.vstack([Xtr, Xa])
    yg = np.concatenate([ytr, ytr])
    m = RandomForestClassifier(n_estimators=100, random_state=42,
                               class_weight="balanced")
    m.fit(Xg, yg)
    return m


print("Etiket dağılımı:", pd.Series(y).value_counts().to_dict())
print("\n=== VİDEO BAZLI DOĞRULAMA (leave-one-video-out, augmentli) ===")

logo = LeaveOneGroupOut()
tum_g, tum_p = [], []
for tr, te in logo.split(X, y, groups=video):
    m = egit(X[tr], y[tr])
    p = m.predict(X[te])
    print(f"  dışarıda: {video[te][0]:14s} -> accuracy "
          f"%{accuracy_score(y[te], p)*100:5.1f} ({len(te)} örnek)")
    tum_g.append(y[te]); tum_p.append(p)

yg, yp = np.concatenate(tum_g), np.concatenate(tum_p)
print(f"\nGenel accuracy: %{accuracy_score(yg, yp)*100:.2f}")
print(classification_report(yg, yp,
                            target_names=["Oturuyor(0)", "Ayakta(1)"],
                            zero_division=0))

model = egit(X, y)
joblib.dump(model, kayit_yolu)
print(f"V4 model kaydedildi: {kayit_yolu}")
