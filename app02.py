# ----------------------------------------------------
# ملف: app.py
# (الخطة البديلة - بناء المسجل يدوياً بالصوت والصورة)
# ----------------------------------------------------
import streamlit as st
import pandas as pd
import os
import time
import av  # مكتبة معالجة الفيديو
import threading  # لإدارة حالة التسجيل

# استيراد مكتبة التسجيل الجديدة
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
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
    st.stop()

# --- 1. إعدادات واجهة Streamlit ---
st.set_page_config(page_title="نظام التنبؤ بالزهايمر", layout="wide", initial_sidebar_state="collapsed")
st.title("🩺 نظام التنبؤ المبكر بمرض الزهايمر")
st.write("اختر إما رفع ملف فيديو موجود أو تسجيل مقطع مباشر لتحليله.")

# المسار المؤقت الموحد
TEMP_VIDEO_PATH = os.path.join("temp_video_for_analysis.mp4")

# قفل لمنع التضارب أثناء الكتابة
lock = threading.Lock()


# --- 2. كلاس معالج الفيديو (للتسجيل - النسخة اليدوية الكاملة) ---
class VideoRecorder(VideoProcessorBase):
    def __init__(self) -> None:
        self.is_recording = False
        self.output_path = TEMP_VIDEO_PATH
        self.out_file = None
        self.video_stream = None
        self.audio_stream = None
        self.audio_sample_rate = 48000  # افتراضي، سيتم تحديثه

    def start_recording(self):
        if os.path.exists(self.output_path):
            os.remove(self.output_path)
        with lock:
            self.out_file = av.open(self.output_path, mode="w")
            self.video_stream = self.out_file.add_stream("h264", rate=24)
            self.video_stream.width = 640
            self.video_stream.height = 480
            self.video_stream.pix_fmt = "yuv420p"

            # سيتم إضافة مسار الصوت عند استلام أول إطار صوتي

        self.is_recording = True
        print("--- بدء التسجيل ---")

    def stop_recording(self):
        self.is_recording = False
        time.sleep(0.5)  # إعطاء فرصة للإطارات الأخيرة
        with lock:
            if self.out_file:
                try:
                    # إغلاق المسارات أولاً
                    if self.video_stream:
                        packet = self.video_stream.encode(None)
                        if packet: self.out_file.mux(packet)
                    if self.audio_stream:
                        packet = self.audio_stream.encode(None)
                        if packet: self.out_file.mux(packet)
                except Exception as e:
                    print(f"خطأ أثناء إنهاء المسارات: {e}")
                finally:
                    # إغلاق الحاوية
                    self.out_file.close()
                    self.out_file = None
                    self.video_stream = None
                    self.audio_stream = None
        print("--- إيقاف التسجيل ---")

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        if not self.is_recording:
            return frame  # إرجاع الإطار كما هو (للعرض فقط)

        with lock:
            if not self.out_file:
                return frame  # تم الإيقاف

            # --- (هذا هو إصلاح الصوت) ---
            if isinstance(frame, av.AudioFrame):
                # إذا كان هذا أول إطار صوتي، قم بإنشاء مسار الصوت
                if self.audio_stream is None:
                    self.audio_stream = self.out_file.add_stream("aac", rate=frame.sample_rate, layout="stereo")
                    self.audio_sample_rate = frame.sample_rate

                # إعادة تشكيل الإطار (Resample) إذا لزم الأمر
                # (ضروري لأن الصوت قد يأتي بمعدلات مختلفة)
                try:
                    # التحقق من أن معدل العينة لم يتغير
                    if frame.sample_rate != self.audio_sample_rate:
                        resampler = av.AudioResampler(
                            format=frame.format,
                            layout=frame.layout,
                            rate=self.audio_sample_rate
                        )
                        frame = resampler.resample(frame)[0]

                    packet = self.audio_stream.encode(frame)
                    if packet:
                        self.out_file.mux(packet)
                except Exception as e:
                    print(f"خطأ في معالجة الصوت: {e}")
                return frame  # لا نعرض الصوت

            # --- (هذا هو كود الفيديو) ---
            elif isinstance(frame, av.VideoFrame):
                img = frame.to_ndarray(format="bgr24")
                new_frame = av.VideoFrame.from_ndarray(img, format="bgr24")

                if new_frame.pts is None: new_frame.pts = frame.pts

                try:
                    packet = self.video_stream.encode(new_frame)
                    if packet:
                        self.out_file.mux(packet)
                except Exception as e:
                    if self.is_recording:
                        print(f"خطأ أثناء كتابة إطار الفيديو: {e}")
                return frame  # إرجاع إطار الفيديو للعرض

        return frame


# --- 3. دالة معالجة الفيديو (لتجنب التكرار) ---
# (هذه الدالة لم تتغير)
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
                if prediction == "sane":
                    st.success(
                        f"**التشخيص المتوقع: {prediction}**")  # (ملاحظة: تأكد من أن 'sane' هي القيمة الصحيحة من النموذج)
                elif prediction == "suspicious":
                    st.warning(f"**التشخيص المتوقع: {prediction}**")  # (تأكد من هذه القيمة)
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
                deleted = True
                print(f"تم حذف الملف المؤقت {video_path} بنجاح.")
                break
            except PermissionError:
                print(f"الملف {video_path} مقفول، المحاولة مرة أخرى...")
                time.sleep(1)
            except Exception as e:
                print(f"خطأ أثناء الحذف: {e}");
                break
        if not deleted: print(f"تحذير: لم نتمكن من حذف {video_path}.")


# --- 4. إنشاء التابات (Tabs) ---
tab1, tab2 = st.tabs(["📁 **رفع ملف فيديو**", "🔴 **تسجيل فيديو مباشر**"])

# --- التاب الأول: رفع ملف ---
with tab1:
    st.subheader("الخيار الأول: رفع ملف فيديو مسجل مسبقاً")
    uploaded_file = st.file_uploader("اختر ملف الفيديو...", type=["mp4", "avi", "mov", "mkv"], key="uploader")
    if uploaded_file is not None:
        with open(TEMP_VIDEO_PATH, "wb") as f:
            f.write(uploaded_file.getbuffer())
        process_video(TEMP_VIDEO_PATH)

# --- التاب الثاني: تسجيل مباشر (الخطة البديلة) ---
with tab2:
    st.subheader("الخيار الثاني: تسجيل فيديو مباشر من الكاميرا")
    st.info("انقر 'Start' لبدء التسجيل ثم 'Stop' لإيقافه.")

    ctx = webrtc_streamer(
        key="recorder",
        mode=WebRtcMode.SENDRECV,

        # استخدام الكلاس اليدوي (الخطة البديلة)
        video_processor_factory=VideoRecorder,

        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        media_stream_constraints={
            "video": {"width": 640, "height": 480},
            "audio": True  # (هام) التأكد من طلب الصوت
        },
        async_processing=True,
    )

    if 'analysis_done' not in st.session_state:
        st.session_state.analysis_done = False

    if ctx.video_processor:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔴 Start Recording", disabled=ctx.video_processor.is_recording):
                ctx.video_processor.start_recording()
                st.session_state.analysis_done = False

        with col2:
            if st.button("⏹️ Stop Recording", disabled=not ctx.video_processor.is_recording):
                ctx.video_processor.stop_recording()
                st.session_state.analysis_done = False
                st.info("تم إيقاف التسجيل. اضغط 'ابدأ التحليل' أدناه.")
                # (استخدام st.rerun() بدلاً من الاسم القديم)
                time.sleep(1)  # إعطاء فرصة لإغلاق الملف
                st.rerun()

                # (المنطق اليدوي: يجب الضغط على زر التحليل)
    if os.path.exists(TEMP_VIDEO_PATH) and \
            (ctx.video_processor and not ctx.video_processor.is_recording) and \
            not st.session_state.analysis_done:

        st.divider()
        st.subheader("التسجيل مكتمل وجاهز للتحليل:")

        if st.button("🔬 **ابدأ تحليل المقطع المسجل**"):
            st.session_state.analysis_done = True
            process_video(TEMP_VIDEO_PATH)
        else:
            st.info("انقر على الزر أعلاه لبدء تحليل الفيديو الذي تم تسجيله.")

    elif ctx.video_processor and ctx.video_processor.is_recording:
        st.session_state.analysis_done = False  # إعادة التعيين أثناء التسجيل