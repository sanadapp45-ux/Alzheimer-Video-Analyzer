# ----------------------------------------------------
# ملف: app.py
# (الملف الرئيسي لتشغيل المشروع)
# ----------------------------------------------------
import streamlit as st
import pandas as pd
import os

# استيراد الدالة الرئيسية من ملف المحرك
# يجب تشغيل هذا الملف أولاً ليقوم بتحميل النماذج
try:
    from feature_extractor import predict_alzheimer_from_video, encoder
except ImportError:
    st.error("خطأ: لم يتم العثور على ملف feature_extractor.py. تأكد من وجود الملفين في نفس المجلد.")
    st.stop()
except Exception as e:
    st.error(f"خطأ عند تحميل النماذج في feature_extractor.py: {e}")
    st.info("تأكد من تشغيل train_model.py أولاً، ومن تثبيت ffmpeg.")
    st.stop()

# --- 1. إعدادات واجهة Streamlit ---
st.set_page_config(page_title="نظام التنبؤ بالزهايمر", layout="wide", initial_sidebar_state="collapsed")
st.title("🩺 نظام التنبؤ المبكر بمرض الزهايمر")
st.write("يرجى رفع مقطع فيديو (mp4, avi, mov) لتحليل الكلام والعواطف والتنبؤ باحتمالية وجود الزهايمر.")

# --- 2. أداة رفع الفيديو ---
uploaded_file = st.file_uploader("اختر ملف الفيديو...", type=["mp4", "avi", "mov", "mkv"])

if uploaded_file is not None:
    # حفظ الملف المؤقت
    TEMP_VIDEO_PATH = os.path.join("temp_video_file.mp4")
    with open(TEMP_VIDEO_PATH, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.video(TEMP_VIDEO_PATH)

    # شريط التقدم
    progress_bar = st.progress(0, text="... البدء بالتحليل ...")

    # --- 3. تشغيل التحليل ---
    try:
        # استدعاء الدالة الرئيسية من الملف الآخر
        prediction, probabilities, features_df, transcript = predict_alzheimer_from_video(TEMP_VIDEO_PATH, progress_bar)

        # --- 4. عرض النتائج ---
        if probabilities:
            st.success("🎉 اكتمل التحليل بنجاح!")

            # تقسيم الواجهة إلى عمودين
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("📊 النتيجة النهائية:")
                # عرض النتيجة باللون المناسب
                if prediction == "سليم":
                    st.success(f"**التشخيص المتوقع: {prediction}**")
                elif prediction == "مشبوه":
                    st.warning(f"**التشخيص المتوقع: {prediction}**")
                else:
                    st.error(f"**التشخيص المتوقع: {prediction}**")

                st.subheader("📈 توزيع الاحتماليات:")
                # تحويل القاموس إلى DataFrame لعرضه
                proba_df = pd.DataFrame(list(probabilities.items()), columns=['الفئة', 'الاحتمالية'])
                st.dataframe(proba_df.style.format({'الاحتمالية': "{:.2%}"}), use_container_width=True)

            with col2:
                st.subheader("📝 النص المستخرج (عبر Whisper):")
                st.text_area("النص:", transcript, height=250)

            st.divider()

            st.subheader("🔬 المؤشرات الـ 12 المستخرجة:")
            st.dataframe(features_df, use_container_width=True)

        else:
            st.error(f"فشل التحليل: {prediction}")

    # (الكود السابق في app.py)
    except Exception as e:
        st.error(f"حدث خطأ فادح أثناء التحليل: {e}")

    finally:
        # --- (الحل) ---
        # محاولة حذف الملف المؤقت مع معالجة أخطاء القفل
        import time

        deleted = False
        # محاولة الحذف 3 مرات
        for i in range(3):
            try:
                if os.path.exists(TEMP_VIDEO_PATH):
                    os.remove(TEMP_VIDEO_PATH)
                deleted = True
                print(f"تم حذف الملف المؤقت {TEMP_VIDEO_PATH} بنجاح.")
                break  # نجحت العملية، اخرج من الحلقة
            except PermissionError:
                print(f"الملف {TEMP_VIDEO_PATH} لا يزال مقفولاً، المحاولة مرة أخرى بعد ثانية واحدة...")
                time.sleep(1)  # انتظر ثانية واحدة
            except Exception as e:
                print(f"خطأ غير متوقع أثناء الحذف: {e}")
                break

        if not deleted:
            print(f"تحذير: لم نتمكن من حذف {TEMP_VIDEO_PATH}. قد لا يزال قيد الاستخدام.")