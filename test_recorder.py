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

st.set_page_config(
    page_title="مسجل فيديو مع صوت",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 مسجل فيديو مع صوت")
st.markdown("---")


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
            # إعدادات الصوت
            CHUNK = 1024
            FORMAT = pyaudio.paInt16
            CHANNELS = 1
            RATE = 44100

            p = pyaudio.PyAudio()

            # استخدام الجهاز الافتراضي
            stream = p.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK
            )

            print("🎵 بدأ تسجيل الصوت...")

            # تسجيل الصوت
            while self.is_recording:
                try:
                    data = stream.read(CHUNK, exception_on_overflow=False)
                    self.frames.append(data)
                except Exception as e:
                    if self.is_recording:
                        print(f"⚠️ خطأ في قراءة الصوت: {e}")
                    break

            # إيقاف وحفظ
            stream.stop_stream()
            stream.close()
            p.terminate()

            # حفظ ملف الصوت
            if self.frames:
                wf = wave.open(self.audio_filename, 'wb')
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(p.get_sample_size(FORMAT))
                wf.setframerate(RATE)
                wf.writeframes(b''.join(self.frames))
                wf.close()
                print(f"✅ تم حفظ الصوت: {len(self.frames)} إطار")
                return True
            return False

        except Exception as e:
            print(f"❌ خطأ في تسجيل الصوت: {e}")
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
            st.error(f"❌ خطأ في بدء تسجيل الفيديو: {e}")
            return False

    def _record(self):
        try:
            # فتح الكاميرا
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("❌ لا يمكن فتح الكاميرا")
                return False

            # إعدادات الفيديو
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
            fps = 20.0

            out = cv2.VideoWriter(self.video_filename, fourcc, fps, (width, height))
            print("🎥 بدأ تسجيل الفيديو...")

            # تسجيل الفيديو
            frame_count = 0
            while self.is_recording and cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    out.write(frame)
                    frame_count += 1

                    # إضافة الإطار للعرض
                    if not self.frame_queue.full():
                        try:
                            self.frame_queue.put(frame.copy(), timeout=0.1)
                        except:
                            pass
                else:
                    time.sleep(0.1)

                time.sleep(0.033)  # ~30 fps

            # تنظيف الموارد
            out.release()
            cap.release()
            print(f"✅ تم حفظ الفيديو: {frame_count} إطار")
            return True

        except Exception as e:
            print(f"❌ خطأ في تسجيل الفيديو: {e}")
            return False

    def stop_recording(self):
        self.is_recording = False
        if self.video_thread:
            self.video_thread.join(timeout=3.0)

    def get_frame(self):
        """الحصول على إطار للمعاينة"""
        try:
            if not self.frame_queue.empty():
                return self.frame_queue.get_nowait()
        except:
            pass
        return None


def main():
    # تهيئة حالة التطبيق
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

    # الشريط الجانبي للمعلومات
    with st.sidebar:
        st.header("ℹ️ معلومات")
        st.write("""
        **ميزات التطبيق:**
        - ✅ تسجيل فيديو عالي الجودة
        - ✅ تسجيل صوت واضح
        - ✅ معاينة مباشرة
        - ✅ عداد زمني
        - ✅ دمج تلقائي
        - ✅ تحميل مباشر
        """)

        if st.session_state.final_file and os.path.exists(st.session_state.final_file):
            file_size = os.path.getsize(st.session_state.final_file) / (1024 * 1024)
            st.metric("حجم آخر فيديو", f"{file_size:.1f} MB")

    # القسم الرئيسي
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("🎯 التحكم في التسجيل")

        # أزرار التحكم
        control_col1, control_col2 = st.columns(2)

        with control_col1:
            if not st.session_state.recording:
                if st.button("**🎤 بدء التسجيل**",
                             type="primary",
                             use_container_width=True,
                             help="بدء تسجيل فيديو مع صوت"):
                    # إنشاء أسماء الملفات
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    video_file = f"video_{timestamp}.avi"
                    audio_file = f"audio_{timestamp}.wav"
                    final_file = f"recording_{timestamp}.mp4"

                    # بدء التسجيل
                    video_started = st.session_state.video_recorder.start_recording(video_file)
                    time.sleep(0.5)
                    audio_started = st.session_state.audio_recorder.start_recording(audio_file)

                    if video_started and audio_started:
                        st.session_state.recording = True
                        st.session_state.show_preview = True
                        st.session_state.video_file = video_file
                        st.session_state.audio_file = audio_file
                        st.session_state.final_file = final_file
                        st.session_state.recording_start_time = time.time()
                        st.session_state.elapsed_time = 0
                        st.session_state.last_update = time.time()
                        st.success("✅ بدأ التسجيل!")
                        st.rerun()
                    else:
                        st.error("❌ فشل في بدء التسجيل")

        with control_col2:
            if st.session_state.recording:
                if st.button("**⏹️ إيقاف التسجيل**",
                             type="secondary",
                             use_container_width=True,
                             help="إيقاف التسجيل وحفظ الفيديو"):
                    st.session_state.show_preview = False
                    with st.spinner("🔄 جاري إيقاف التسجيل وحفظ الملف..."):
                        # إيقاف المسجلات
                        st.session_state.video_recorder.stop_recording()
                        st.session_state.audio_recorder.stop_recording()
                        time.sleep(1)

                        # دمج الفيديو والصوت
                        success = False
                        video_exists = os.path.exists(st.session_state.video_file)
                        audio_exists = os.path.exists(st.session_state.audio_file)

                        if video_exists and audio_exists:
                            try:
                                cmd = [
                                    'ffmpeg', '-y',
                                    '-i', st.session_state.video_file,
                                    '-i', st.session_state.audio_file,
                                    '-c:v', 'libx264',
                                    '-c:a', 'aac',
                                    '-strict', 'experimental',
                                    '-shortest',
                                    st.session_state.final_file
                                ]

                                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

                                if result.returncode == 0 and os.path.exists(st.session_state.final_file):
                                    # تنظيف الملفات المؤقتة
                                    try:
                                        os.remove(st.session_state.video_file)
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
                        st.rerun()

        # عداد الثواني - يعمل مع Auto Refresh
        if st.session_state.recording:
            st.markdown("---")
            st.subheader("⏱️ مدة التسجيل")

            # حساب الوقت المنقضي
            current_time = time.time()
            elapsed_seconds = int(current_time - st.session_state.recording_start_time)
            st.session_state.elapsed_time = elapsed_seconds

            # تحويل الثواني إلى دقائق وثواني
            minutes = elapsed_seconds // 60
            seconds = elapsed_seconds % 60

            # عرض العداد بشكل كبير
            timer_col1, timer_col2, timer_col3 = st.columns([1, 2, 1])
            with timer_col2:
                st.markdown(f"""
                <div style="text-align: center; padding: 30px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                border-radius: 20px; margin: 20px 0; border: 3px solid white; box-shadow: 0 10px 30px rgba(0,0,0,0.3);">
                    <h1 style="color: white; font-size: 72px; margin: 0; font-weight: bold; font-family: 'Arial', sans-serif;">
                        {minutes:02d}:{seconds:02d}
                    </h1>
                    <p style="color: white; font-size: 18px; margin: 15px 0 0 0; font-weight: bold;">
                        ⏰ دقائق : ثواني
                    </p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")

            # Auto Refresh كل ثانية
            if current_time - st.session_state.last_update >= 1:
                st.session_state.last_update = current_time
                st.rerun()

        # مؤشرات الحالة
        if st.session_state.recording:
            st.info("### 📊 حالة النظام")
            status_col1, status_col2, status_col3 = st.columns(3)

            with status_col1:
                st.metric("الحالة", "🔴 تسجيل", delta="نشط")

            with status_col2:
                minutes = st.session_state.elapsed_time // 60
                seconds = st.session_state.elapsed_time % 60
                st.metric("المدة", f"{minutes:02d}:{seconds:02d}")

            with status_col3:
                st.metric("الكاميرا", "✅ نشطة")

    with col2:
        st.subheader("👁️ المعاينة")

        # المعاينة الحية
        if st.session_state.recording and st.session_state.show_preview:
            st.warning("🔴 التسجيل جاري...")

            preview_placeholder = st.empty()
            last_frame_time = time.time()

            try:
                while st.session_state.show_preview and st.session_state.recording:
                    frame = st.session_state.video_recorder.get_frame()
                    if frame is not None:
                        # تحويل الإطار
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                        # عرض الإطار
                        preview_placeholder.image(frame_rgb, width='stretch')

                        last_frame_time = time.time()
                    else:
                        # التحقق من انقطاع الاتصال
                        if time.time() - last_frame_time > 3:
                            st.error("⚠️ فقدان الاتصال بالكاميرا")
                            break

                    time.sleep(0.1)

            except Exception as e:
                st.error(f"❌ خطأ في المعاينة: {e}")
            finally:
                preview_placeholder.empty()

        elif not st.session_state.recording:
            st.info("💡 اضغط 'بدء التسجيل' لرؤية المعاينة")

    # عرض الفيديو النهائي
    if st.session_state.final_file and os.path.exists(st.session_state.final_file):
        st.markdown("---")
        st.subheader("🎉 الفيديو النهائي")

        # معلومات الفيديو
        info_col1, info_col2, info_col3 = st.columns(3)

        with info_col1:
            file_size = os.path.getsize(st.session_state.final_file) / (1024 * 1024)
            st.info(f"**الحجم:** {file_size:.1f} MB")

        with info_col2:
            file_time = os.path.getctime(st.session_state.final_file)
            st.info(f"**الوقت:** {datetime.fromtimestamp(file_time).strftime('%H:%M:%S')}")

        with info_col3:
            st.info(f"**التاريخ:** {datetime.fromtimestamp(file_time).strftime('%Y-%m-%d')}")

        # عرض الفيديو
        st.video(st.session_state.final_file)

        # زر التحميل
        with open(st.session_state.final_file, "rb") as f:
            st.download_button(
                "**📥 تحميل الفيديو**",
                f,
                file_name=os.path.basename(st.session_state.final_file),
                mime="video/mp4",
                use_container_width=True,
                help="تحميل الفيديو المسجل إلى جهازك"
            )

    # قسم استكشاف الأخطاء
    with st.expander("🔧 استكشاف الأخطاء وإصلاحها", expanded=False):
        if st.button("🔄 إعادة تعيين التطبيق", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()


if __name__ == "__main__":
    main()