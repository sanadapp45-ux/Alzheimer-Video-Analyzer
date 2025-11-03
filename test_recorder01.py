import streamlit as st
import cv2
import pyaudio
import wave
import os
from datetime import datetime
import subprocess
import threading
import time

st.set_page_config(page_title="مسجل فيديو مع صوت", layout="wide")
st.title("🎥 مسجل فيديو مع صوت")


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
                    print(f"⚠️ خطأ في قراءة الصوت: {e}")
                    break

            # إيقاف وحفظ
            stream.stop_stream()
            stream.close()
            p.terminate()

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
        self.frame_queue = queue.Queue(maxsize=30)  # حد أقصى للإطارات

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
            # فتح الكاميرا مرة واحدة فقط
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("❌ لا يمكن فتح الكاميرا")
                return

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

                    # إضافة الإطار للعرض (إذا كان هناك مساحة)
                    if not self.frame_queue.full():
                        self.frame_queue.put(frame.copy())
                else:
                    time.sleep(0.1)  # انتظار إذا فشلت القراءة

                time.sleep(0.033)  # ~30 fps

            out.release()
            cap.release()
            print(f"✅ تم حفظ الفيديو: {frame_count} إطار")

        except Exception as e:
            print(f"❌ خطأ في تسجيل الفيديو: {e}")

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
    # حالة التطبيق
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

    st.write("### تسجيل فيديو مع صوت")

    # أزرار التحكم
    col1, col2 = st.columns(2)

    with col1:
        if not st.session_state.recording:
            if st.button("🎤 بدء التسجيل", type="primary", use_container_width=True):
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
                    st.success("✅ بدأ التسجيل!")
                else:
                    st.error("❌ فشل في بدء التسجيل")

    with col2:
        if st.session_state.recording:
            if st.button("⏹️ إيقاف التسجيل", type="secondary", use_container_width=True):
                st.session_state.show_preview = False
                with st.spinner("جاري الإيقاف والحفظ..."):
                    # إيقاف المسجلات
                    st.session_state.video_recorder.stop_recording()
                    st.session_state.audio_recorder.stop_recording()
                    time.sleep(1)

                    # الدمج
                    success = False
                    if (os.path.exists(st.session_state.video_file) and
                            os.path.exists(st.session_state.audio_file)):

                        try:
                            cmd = [
                                'ffmpeg', '-y',
                                '-i', st.session_state.video_file,
                                '-i', st.session_state.audio_file,
                                '-c:v', 'libx264',
                                '-c:a', 'aac',
                                '-strict', 'experimental',
                                st.session_state.final_file
                            ]

                            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

                            if result.returncode == 0:
                                try:
                                    os.remove(st.session_state.video_file)
                                    os.remove(st.session_state.audio_file)
                                except:
                                    pass
                                success = True
                        except Exception as e:
                            st.error(f"❌ خطأ في الدمج: {e}")

                    st.session_state.recording = False
                    if success:
                        st.success("✅ تم الحفظ بنجاح!")
                    else:
                        st.error("❌ فشل في الحفظ")

    # المعاينة من نفس الكاميرا المستخدمة في التسجيل
    if st.session_state.recording and st.session_state.show_preview:
        st.warning("🔴 التسجيل جاري...")

        preview_placeholder = st.empty()
        last_frame_time = time.time()

        try:
            while st.session_state.show_preview:
                frame = st.session_state.video_recorder.get_frame()
                if frame is not None:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    preview_placeholder.image(frame_rgb, width='stretch')
                    last_frame_time = time.time()
                else:
                    # إذا لم يكن هناك إطار جديد، نتحقق من الوقت
                    if time.time() - last_frame_time > 5:  # 5 ثواني بدون إطارات
                        st.error("⚠️ فقدان الاتصال بالكاميرا")
                        break

                time.sleep(0.1)
        except Exception as e:
            st.error(f"❌ خطأ في المعاينة: {e}")
        finally:
            preview_placeholder.empty()

    # عرض الفيديو النهائي
    if st.session_state.final_file and os.path.exists(st.session_state.final_file):
        st.success("🎉 الفيديو النهائي")
        st.video(st.session_state.final_file)

        with open(st.session_state.final_file, "rb") as f:
            st.download_button(
                "📥 تحميل الفيديو",
                f,
                file_name=os.path.basename(st.session_state.final_file),
                mime="video/mp4",
                use_container_width=True
            )

    # استكشاف الأخطاء
    with st.expander("🔧 إصلاح المشاكل"):
        st.write("""
        **إذا ظهرت تحذيرات الكاميرا:**
        - هذا طبيعي ولا يؤثر على التسجيل
        - التطبيق يستمر في العمل

        **لتحسين الأداء:**
        - أغلق التطبيقات الأخرى التي تستخدم الكاميرا
        - استخدم إضاءة جيدة
        - تأكد من توصيل الميكروفون
        """)

        if st.button("🔄 إعادة التشغيل", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()


if __name__ == "__main__":
    import queue  # أضف هذا في الأعلى

    main()