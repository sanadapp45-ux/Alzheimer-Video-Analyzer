# ----------------------------------------------------
# ملف: train_model.py
# (يُشغّل مرة واحدة فقط لإعداد النموذج)
# ----------------------------------------------------
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import sys
import os

print("--- 🚀 بدء تدريب النموذج المؤقت ---")

DATA_FILE = 'synthetic_alzheimer_dataset_v2.csv'
MODEL_PATH = 'alzheimer_model.joblib'
ENCODER_PATH = 'label_encoder.joblib'

# 1. تحميل البيانات
if not os.path.exists(DATA_FILE):
    print(f"!!! خطأ: لم يتم العثور على الملف {DATA_FILE}")
    print("يرجى التأكد من وجود ملف البيانات الاصطناعية في نفس المجلد.")
    sys.exit()

df = pd.read_csv(DATA_FILE)
print(f"تم تحميل {len(df)} عينة من البيانات الاصطناعية.")

# 2. تجهيز البيانات
X = df.drop('Diagnosis', axis=1)
y = df['Diagnosis']

# حفظ أسماء المؤشرات (مهم جداً)
feature_names = list(X.columns)
joblib.dump(feature_names, 'feature_names.joblib')
print("تم حفظ أسماء المؤشرات.")

# ترميز الهدف (y)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# 3. تدريب النموذج
# سنقوم بتدريب النموذج على **كامل البيانات** لجعله أقوى ما يمكن
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

print(f"... جاري تدريب نموذج RandomForestClassifier على {len(X)} عينة ...")
model.fit(X, y_encoded)
print("... اكتمل التدريب.")

# 4. حفظ النموذج وأداة الترميز
joblib.dump(model, MODEL_PATH)
joblib.dump(encoder, ENCODER_PATH)

print("\n--- ✅ اكتمل الإعداد بنجاح ---")
print(f"✅ تم حفظ النموذج المدرب في: {MODEL_PATH}")
print(f"✅ تم حفظ أداة الترميز في: {ENCODER_PATH}")