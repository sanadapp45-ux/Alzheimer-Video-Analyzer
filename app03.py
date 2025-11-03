# ----------------------------------------------------
# ملف: app.py
# (النسخة النهائية للنشر أونلاين)
# ----------------------------------------------------
import streamlit as st
import pandas as pd
import os
import time
import av  # مكتبة معالجة الفيديو

# استيراد مكتبة التسجيل
from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode
)

# استيراد الدالة الرئيسية من ملف المحرك
try:
    from feature_extractor import predict_alzheimer_from_video, encoder
except ImportError:
    st.error("خطأ: لم يتم العثور على ملف feature_extractor.py.")
    st.stop()
except Exception as e:
    st.error(f"خطأ عند تحميل النماذج في feature_extractor.py: {e}")
    st.info("تأكد من تشغيل train_model.py أولاً، ومن تثبيت ffmpeg.")
    st.stop()

# --- 1. إعدادات واجهة Streamlit ---
st.set_page_config(page_title="نظام التنبؤ بالزهايمر", layout="wide", initial_sidebar_state="collapsed")
st.title("🩺 نظام التنبؤ المبكر بمرض الزهايمر")
st.write("اختر إما رفع ملف فيديو موجود أو تسجيل مقطع مباشر لتحليله.")

# المسار المؤقت الموحد
TEMP_VIDEO_PATH = os.path.join("temp_video_for_analysis.mp4")


# --- 2. دالة معالجة الفيديو (لتجنب التكرار) ---
def process_video(video_path):
    try:
        if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
            st.error("خطأ: ملف الفيديو المؤقت فارغ أو غير موجود (ربما فشل التسجيل).")
            return

        st.video(video_path)
        progress_bar = st.progress(0, text="... البدء بالتحليل ...")

        prediction, probabilities, features_df, transcript = predict_alzheimer_from_video(video_path, progress_bar)

        if probabilities:
            st.success("🎉 اكتمل التحليل بنجاح!")
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📊 النتيجة النهائية:")
                if prediction == "سليم":
                    st.success(f"**التشخيص المتوقع: {prediction}**")
                elif prediction == "مشبوه":
                    st.warning(f"**التشخيص المتوقع: {prediction}**")
                else:
                    st.error(f"**التشخيص المتوقع: {prediction}**")
                st.subheader("📈 توزيع الاحتماليات:")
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
    except Exception as e:
        st.error(f"حدث خطأ فادح أثناء التحليل: {e}")
    finally:
        # (كود الحذف الآمن)
        deleted = False
        for i in range(5):
            try:
                if os.path.exists(video_path): os.remove(video_path)
                deleted = True;
                break
            except PermissionError:
                time.sleep(1)
            except Exception as e:
                print(f"خطأ أثناء الحذف: {e}");
                break
        if not deleted: print(f"تحذير: لم نتمكن من حذف {video_path}.")


# --- 3. إنشاء التابات (Tabs) ---
tab1, tab2 = st.tabs(["📁 **رفع ملف فيديو**", "🔴 **تسجيل فيديو مباشر**"])

# --- التاب الأول: رفع ملف ---
with tab1:
    st.subheader("الخيار الأول: رفع ملف فيديو مسجل مسبقاً")
    uploaded_file = st.file_uploader("اختر ملف الفيديو...", type=["mp4", "avi", "mov", "mkv", "webm"], key="uploader")
    if uploaded_file is not None:
        with open(TEMP_VIDEO_PATH, "wb") as f:
            f.write(uploaded_file.getbuffer())
        process_video(TEMP_VIDEO_PATH)

# --- التاب الثاني: تسجيل مباشر (النسخة الحديثة للنشر) ---
with tab2:
    st.subheader("الخيار الثاني: تسجيل فيديو مباشر من الكاميرا")
    st.info("انقر 'Start' في نافذة الفيديو لبدء التسجيل ثم 'Stop' لإيقافه. سيبدأ التحليل تلقائياً.")


    # (هام) دالة لإنشاء ملف التسجيل
    def recorder_factory():
        if os.path.exists(TEMP_VIDEO_PATH):
            os.remove(TEMP_VIDEO_PATH)
        return av.open(TEMP_VIDEO_PATH, mode="w")


    ctx = webrtc_streamer(
        key="recorder",
        mode=WebRtcMode.SENDRECV,

        # (هذه الخاصية هي الصحيحة للإصدارات الحديثة)
        recorder_factory=recorder_factory,

        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        media_stream_constraints={
            "video": {"width": 640, "height": 480},
            "audio": True  # التأكد من طلب الصوت
        },
        async_processing=True,
    )

    if 'analysis_done' not in st.session_state:
        st.session_state.analysis_done = False

    if ctx.state.playing == False:
        if os.path.exists(TEMP_VIDEO_PATH) and os.path.getsize(TEMP_VIDEO_PATH) > 0:
            if not st.session_state.analysis_done:
                st.info("تم إيقاف التسجيل... بدء التحليل التلقائي...")
                process_video(TEMP_VIDEO_PATH)
                st.session_state.analysis_done = True
    elif ctx.state.playing == True:
        st.session_state.analysis_done = False