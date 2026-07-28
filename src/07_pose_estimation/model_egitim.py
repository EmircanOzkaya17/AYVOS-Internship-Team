import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1. Veri Setini Yükle
csv_yolu = 'results/07_pose_estimation/eylem_veriseti.csv'

# Veriyi okuyoruz (Sütun başlıklarımız olmadığı için header=None diyoruz)
df = pd.read_csv(csv_yolu, header=None)

# 2. X (Özellikler) ve y (Etiketler) Olarak Veriyi Böl
# İlk 34 sütun YOLO'nun bulduğu (x, y) koordinatlarıdır -> X
X = df.iloc[:, :-1].values 

# Son sütun (0: Oturuyor, 1: Ayakta) bizim etiketimizdir -> y
y = df.iloc[:, -1].values

# 3. Veriyi Eğitim ve Test Olarak İkiye Ayır
# Verinin %80'ini modele öğretmek için, %20'sini ise modeli test etmek için ayırıyoruz.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Eğitim için ayrılan satır sayısı: {len(X_train)}")
print(f"Test için ayrılan satır sayısı: {len(X_test)}")
print("Model eğitiliyor, lütfen bekleyin...\n")

# 4. Modeli Oluştur ve Eğit (Random Forest)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Modelin Başarısını (Doğruluğunu) Test Et
y_pred = model.predict(X_test)
dogruluk = accuracy_score(y_test, y_pred)

print(f"--- EĞİTİM TAMAMLANDI ---")
print(f"Modelin Test Başarısı (Accuracy): %{dogruluk * 100:.2f}")

# 6. Eğitilen Modeli Diske Kaydet (.pkl formatında)
kayit_yolu = 'results/07_pose_estimation/eylem_modeli.pkl'
joblib.dump(model, kayit_yolu)

print(f"\nAkıllı modelin şuraya kaydedildi: {kayit_yolu}")
print("Artık bu .pkl dosyasını canlı videolarda kullanabilirsin!")