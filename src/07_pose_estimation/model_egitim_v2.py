"""V2 model eğitimi — base model (eylem_modeli.pkl) DEĞİŞTİRİLMEZ.

Girdi : eylem_veriseti_v2.csv  (34 koordinat + etiket + kaynak video)
Çıktı : eylem_modeli_v2.pkl

Not: buradaki accuracy rastgele kare bölmesiyle hesaplanır ve ardışık-kare
sızıntısı yüzünden İYİMSERDİR. Gerçek değerlendirme, eğitime hiç girmeyen
sitting8/9/10 videolarında yapılır (test_v2.py).
"""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

csv_yolu = 'results/07_pose_estimation/eylem_veriseti_v2.csv'
kayit_yolu = 'results/07_pose_estimation/eylem_modeli_v2.pkl'

df = pd.read_csv(csv_yolu, header=None)
X = df.iloc[:, :-2].values          # 34 koordinat
y = df.iloc[:, -2].values.astype(int)  # etiket (son sütun kaynak video, atlanır)

print("Etiket dağılımı:", pd.Series(y).value_counts().to_dict())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"\nAccuracy (kare bölmesi — sızıntılı, iyimser): "
      f"%{accuracy_score(y_test, y_pred) * 100:.2f}")
print(classification_report(y_test, y_pred,
                            target_names=['Oturuyor(0)', 'Ayakta(1)'],
                            zero_division=0))

joblib.dump(model, kayit_yolu)
print(f"V2 model kaydedildi: {kayit_yolu}")
print("Gerçek sınav: test_v2.py (sitting8/9/10)")
