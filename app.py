import streamlit as st
import cv2
import pyaudio
import wave
import os
from datetime import datetime
import subprocess
import threading
import time
import queue
import pandas as pd

# --- (جديد) استيراد المحلل من الملف المنفصل ---
try:
    from feature_extractor import predict_alzheimer_from_video, encoder
except ImportError:
    st.error("خطأ: لم يتم العثور على ملف feature_extractor.py. تأكد من وجوده.")
    st.stop()
except Exception as e:
    st.error(f"خطأ عند تحميل النماذج في feature_extractor.py: {e}")
    st.info("تأكد من تشغيل train_model.py أولاً، ومن تثبيت ffmpeg.")
    st.stop()


# -----------------------------------------------
# --- (هذا الكود بالكامل من ملفك الناجح) ---
# -----------------------------------------------
class AudioRecorder:
    def __init__(self):
        self.is_recording = False
        self.frames = []
        self.audio_thread = None

    def start_recording(self, audio_filename):
        try:
            self.is_recording = True
            self.frames = []
            self.audio_filename = audio_filename

            self.audio_thread = threading.Thread(target=self._record)
            self.audio_thread.daemon = True
            self.audio_thread.start()
            return True
        except Exception as e:
            st.error(f"خطأ في بدء تسجيل الصوت: {e}")
            return False

    def _record(self):
        try:
            CHUNK = 1024;
            FORMAT = pyaudio.paInt16;
            CHANNELS = 1;
            RATE = 44100
            p = pyaudio.PyAudio()
            stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)
            print("🎵 بدأ تسجيل الصوت...")
            while self.is_recording:
                try:
                    data = stream.read(CHUNK, exception_on_overflow=False)
                    self.frames.append(data)
                except Exception as e:
                    if self.is_recording: print(f"⚠️ خطأ في قراءة الصوت: {e}"); break
            stream.stop_stream();
            stream.close();
            p.terminate()
            if self.frames:
                wf = wave.open(self.audio_filename, 'wb');
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(p.get_sample_size(FORMAT));
                wf.setframerate(RATE)
                wf.writeframes(b''.join(self.frames));
                wf.close()
                print(f"✅ تم حفظ الصوت: {len(self.frames)} إطار");
                return True
            return False
        except Exception as e:
            print(f"❌ خطأ في تسجيل الصوت: {e}");
            return False

    def stop_recording(self):
        self.is_recording = False
        if self.audio_thread:
            self.audio_thread.join(timeout=2.0)


class VideoRecorder:
    def __init__(self):
        self.is_recording = False
        self.video_thread = None
        self.frame_queue = queue.Queue(maxsize=30)

    def start_recording(self, video_filename):
        try:
            self.is_recording = True
            self.video_filename = video_filename
            self.video_thread = threading.Thread(target=self._record)
            self.video_thread.daemon = True
            self.video_thread.start()
            return True
        except Exception as e:
            st.error(f"❌ خطأ في بدء تسجيل الفيديو: {e}");
            return False

    def _record(self):
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened(): print("❌ لا يمكن فتح الكاميرا"); return False
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
            fps = 20.0
            out = cv2.VideoWriter(self.video_filename, fourcc, fps, (width, height))
            print("🎥 بدأ تسجيل الفيديو...");
            frame_count = 0
            while self.is_recording and cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    out.write(frame);
                    frame_count += 1
                    if not self.frame_queue.full():
                        try:
                            self.frame_queue.put(frame.copy(), timeout=0.1)
                        except:
                            pass
                else:
                    time.sleep(0.1)
                time.sleep(0.033)  # ~30 fps
            out.release();
            cap.release()
            print(f"✅ تم حفظ الفيديو: {frame_count} إطار");
            return True
        except Exception as e:
            print(f"❌ خطأ في تسجيل الفيديو: {e}");
            return False

    def stop_recording(self):
        self.is_recording = False
        if self.video_thread:
            self.video_thread.join(timeout=3.0)

    def get_frame(self):
        try:
            if not self.frame_queue.empty(): return self.frame_queue.get_nowait()
        except:
            pass
        return None


# -----------------------------------------------
# --- (نهاية الكود الخاص بك) ---
# -----------------------------------------------

# --- (جديد) دوال مساعدة لدمج الواجهة ---

def display_analysis_results(prediction, probabilities, features_df, transcript):
    """دالة موحدة لعرض نتائج التحليل"""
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


def process_video_and_analyze(video_path, placeholder):
    """
    تأخذ مسار الفيديو، تعرضه، تستدعي المحلل، وتعرض النتائج.
    """
    try:
        # عرض الفيديو الذي سيتم تحليله
        placeholder.video(video_path)

        # إظهار شريط التقدم
        progress_bar = placeholder.progress(0, text="... البدء بالتحليل ...")

        # استدعاء دالة التحليل من الملف المنفصل
        prediction, probabilities, features_df, transcript = predict_alzheimer_from_video(video_path, progress_bar)

        # مسح شريط التقدم والفيديو
        placeholder.empty()

        # عرض النتائج
        if probabilities:
            display_analysis_results(prediction, probabilities, features_df, transcript)
        else:
            st.error(f"فشل التحليل: {prediction}")

    except Exception as e:
        st.error(f"حدث خطأ فادح أثناء التحليل: {e}")
    finally:
        # (اختياري) حذف الملفات المؤقتة بعد التحليل
        # if os.path.exists(video_path):
        #     os.remove(video_path)
        pass


# --- (جديد) الواجهة الرئيسية للتطبيق (main) ---

def main():
    st.set_page_config(page_title="نظام التنبؤ بالزهايمر", page_icon="🎥", layout="wide")
    st.title("🩺 نظام التنبؤ المبكر بمرض الزهايمر")
    st.markdown("---")

    # تهيئة حالة التطبيق للمسجل (من الكود الخاص بك)
    if 'audio_recorder' not in st.session_state:
        st.session_state.audio_recorder = AudioRecorder()
    if 'video_recorder' not in st.session_state:
        st.session_state.video_recorder = VideoRecorder()
    if 'recording' not in st.session_state:
        st.session_state.recording = False
    if 'final_file' not in st.session_state:
        st.session_state.final_file = None
    if 'recording_start_time' not in st.session_state:
        st.session_state.recording_start_time = None
    if 'show_preview' not in st.session_state:
        st.session_state.show_preview = False
    if 'elapsed_time' not in st.session_state:
        st.session_state.elapsed_time = 0
    if 'last_update' not in st.session_state:
        st.session_state.last_update = 0

    # إنشاء التابات
    tab1, tab2 = st.tabs(["📁 **رفع ملف فيديو**", "🔴 **تسجيل فيديو مباشر**"])

    # --- التاب الأول: رفع ملف ---
    with tab1:
        st.subheader("الخيار الأول: رفع ملف فيديو مسجل مسبقاً")
        uploaded_file = st.file_uploader("اختر ملف الفيديو...", type=["mp4", "avi", "mov", "mkv", "webm"],
                                         key="uploader")

        # حاوية لعرض النتائج
        upload_results_placeholder = st.empty()

        if uploaded_file is not None:
            # حفظ الملف المرفوع مؤقتاً
            TEMP_UPLOAD_PATH = "temp_uploaded_video.mp4"
            with open(TEMP_UPLOAD_PATH, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # بدء التحليل
            process_video_and_analyze(TEMP_UPLOAD_PATH, upload_results_placeholder)

    # --- التاب الثاني: تسجيل مباشر (الكود الخاص بك) ---
    with tab2:
        # الشريط الجانبي (من الكود الخاص بك - تم نقله هنا)
        with st.sidebar:
            st.header("ℹ️ معلومات التسجيل")
            st.write("هذا القسم خاص بالتسجيل المباشر.")
            if st.session_state.final_file and os.path.exists(st.session_state.final_file):
                file_size = os.path.getsize(st.session_state.final_file) / (1024 * 1024)
                st.metric("حجم آخر فيديو", f"{file_size:.1f} MB")

            with st.expander("🔧 استكشاف الأخطاء وإصلاحها", expanded=False):
                if st.button("🔄 إعادة تعيين التطبيق", use_container_width=True):
                    for key in list(st.session_state.keys()):
                        del st.session_state[key]
                    st.rerun()

        # القسم الرئيسي للمسجل (من الكود الخاص بك)
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("🎯 التحكم في التسجيل")
            control_col1, control_col2 = st.columns(2)

            with control_col1:
                if not st.session_state.recording:
                    if st.button("**🎤 بدء التسجيل**", type="primary", use_container_width=True):
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        video_file = f"video_{timestamp}.avi"
                        audio_file = f"audio_{timestamp}.wav"
                        final_file = f"recording_{timestamp}.mp4"

                        video_started = st.session_state.video_recorder.start_recording(video_file)
                        time.sleep(0.5)
                        audio_started = st.session_state.audio_recorder.start_recording(audio_file)

                        if video_started and audio_started:
                            st.session_state.recording = True;
                            st.session_state.show_preview = True
                            st.session_state.video_file = video_file;
                            st.session_state.audio_file = audio_file
                            st.session_state.final_file = final_file;
                            st.session_state.recording_start_time = time.time()
                            st.session_state.elapsed_time = 0;
                            st.session_state.last_update = time.time()
                            st.success("✅ بدأ التسجيل!");
                            st.rerun()
                        else:
                            st.error("❌ فشل في بدء التسجيل")

            with control_col2:
                if st.session_state.recording:
                    if st.button("**⏹️ إيقاف التسجيل والتحليل**", type="secondary", use_container_width=True):
                        st.session_state.show_preview = False
                        with st.spinner("🔄 جاري إيقاف التسجيل وحفظ الملف..."):
                            st.session_state.video_recorder.stop_recording()
                            st.session_state.audio_recorder.stop_recording()
                            time.sleep(1)

                            success = False
                            if os.path.exists(st.session_state.video_file) and os.path.exists(
                                    st.session_state.audio_file):
                                try:
                                    cmd = ['ffmpeg', '-y', '-i', st.session_state.video_file, '-i',
                                           st.session_state.audio_file,
                                           '-c:v', 'libx264', '-c:a', 'aac', '-strict', 'experimental', '-shortest',
                                           st.session_state.final_file]
                                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                                    if result.returncode == 0 and os.path.exists(st.session_state.final_file):
                                        try:
                                            os.remove(st.session_state.video_file);
                                            os.remove(st.session_state.audio_file)
                                        except:
                                            pass
                                        success = True
                                        st.success("✅ تم حفظ الفيديو مع الصوت بنجاح!")
                                    else:
                                        st.error(f"❌ خطأ في الدمج: {result.stderr}")
                                except Exception as e:
                                    st.error(f"❌ خطأ في الدمج: {e}")
                            else:
                                st.error("❌ الملفات المؤقتة غير موجودة")

                            st.session_state.recording = False
                            st.session_state.elapsed_time = 0

                            # (جديد) التحقق من نجاح الدمج وبدء التحليل
                            if success:
                                st.session_state.run_analysis = True  # علم لبدء التحليل
                            st.rerun()

            # عداد الثواني
            if st.session_state.recording:
                st.markdown("---")
                st.subheader("⏱️ مدة التسجيل")
                current_time = time.time()
                elapsed_seconds = int(current_time - st.session_state.recording_start_time)
                st.session_state.elapsed_time = elapsed_seconds
                minutes = elapsed_seconds // 60;
                seconds = elapsed_seconds % 60
                timer_col1, timer_col2, timer_col3 = st.columns([1, 2, 1])
                with timer_col2:
                    st.markdown(f"""<div style="text-align: center; padding: 20px; background: #f0f2f6; border-radius: 10px; margin: 10px 0;">
                                    <h1 style="color: #333; font-size: 48px; margin: 0;">{minutes:02d}:{seconds:02d}</h1>
                                </div>""", unsafe_allow_html=True)
                if current_time - st.session_state.last_update >= 1:
                    st.session_state.last_update = current_time;
                    st.rerun()

        with col2:
            st.subheader("👁️ المعاينة")
            if st.session_state.recording and st.session_state.show_preview:
                st.warning("🔴 التسجيل جاري...")
                preview_placeholder = st.empty()
                last_frame_time = time.time()
                try:
                    while st.session_state.show_preview and st.session_state.recording:
                        frame = st.session_state.video_recorder.get_frame()
                        if frame is not None:
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            preview_placeholder.image(frame_rgb)
                            last_frame_time = time.time()
                        else:
                            if time.time() - last_frame_time > 5:  # زيادة المهلة
                                st.error("⚠️ فقدان الاتصال بالكاميرا");
                                break
                        time.sleep(0.1)
                except Exception as e:
                    st.error(f"❌ خطأ في المعاينة: {e}")
                finally:
                    preview_placeholder.empty()
            elif not st.session_state.recording:
                st.info("💡 اضغط 'بدء التسجيل' لرؤية المعاينة")

        # --- (جديد) قسم التحليل ---
        st.markdown("---")
        st.subheader("🤖 نتائج التحليل")

        # حاوية لعرض نتائج التحليل
        analysis_placeholder = st.empty()

        # التحقق إذا كان يجب تشغيل التحليل (بعد الضغط على إيقاف)
        if 'run_analysis' in st.session_state and st.session_state.run_analysis:
            if st.session_state.final_file and os.path.exists(st.session_state.final_file):
                # بدء التحليل على الملف المدمج
                process_video_and_analyze(st.session_state.final_file, analysis_placeholder)

                # عرض الفيديو النهائي وزر التحميل
                st.video(st.session_state.final_file)
                with open(st.session_state.final_file, "rb") as f:
                    st.download_button("**📥 تحميل الفيديو**", f,
                                       file_name=os.path.basename(st.session_state.final_file),
                                       mime="video/mp4", use_container_width=True)
            else:
                st.error("❌ لم يتم العثور على الملف النهائي للتحليل.")

            # إعادة تعيين العلم
            del st.session_state.run_analysis


if __name__ == "__main__":
    main()