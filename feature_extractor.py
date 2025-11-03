# ----------------------------------------------------
# ملف: feature_extractor.py
# (يحتوي على جميع دوال المعالجة والنموذج)
# ----------------------------------------------------
import cv2
import numpy as np
import pandas as pd
import librosa
from moviepy import VideoFileClip
from deepface import DeepFace
import whisper
import joblib
import warnings
import os
import sys

# --- 0. إعدادات أولية ---
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

TEMP_AUDIO_PATH = "temp_audio_for_analysis.wav"

# --- 1. تحميل النماذج (عند بدء تشغيل البرنامج) ---
try:
    model = joblib.load('alzheimer_model.joblib')
    encoder = joblib.load('label_encoder.joblib')
    feature_names = joblib.load('feature_names.joblib')
    # ملاحظة: قم بتغيير "base" إلى "tiny" إذا كان جهازك بطيئاً
    whisper_model = whisper.load_model("base")
except FileNotFoundError:
    print("!!! خطأ: ملفات النموذج غير موجودة. يرجى تشغيل train_model.py أولاً !!!")
    sys.exit()
except Exception as e:
    print(f"!!! خطأ في تحميل whisper (تأكد من تثبيت ffmpeg): {e} !!!")
    sys.exit()

print("--- ✅ تم تحميل جميع النماذج بنجاح (RandomForest, Encoder, Whisper) ---")


# --- 2. دوال استخراج المؤشرات ---

# (في ملف feature_extractor.py)

def analyze_audio_features(video_path, progress_bar):
    """ (النسخة الاحترافية) تستخرج المؤشرات السمعية واللغوية """
    video_clip = None  # تعريف المتغير خارج الـ try
    try:
        video_clip = VideoFileClip(video_path)
        video_clip.audio.write_audiofile(TEMP_AUDIO_PATH, logger=None, codec='pcm_s16le')
    except Exception as e:
        print(f"!!! خطأ أثناء استخراج الصوت: {e} !!!")
        return None
    finally:
        # (جديد) التأكد من إغلاق الفيديو دائمًا
        if video_clip:
            video_clip.close()
            if video_clip.audio:
                video_clip.audio.close()

    progress_bar.progress(10, text="... [صوتي]: جاري تحليل المؤشرات السمعية (Librosa) ...")

    try:
        y, sr = librosa.load(TEMP_AUDIO_PATH, sr=16000)
        # ... (بقية كود Librosa) ...
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_variation = np.std(pitches[pitches > 0]) if np.any(pitches > 0) else 0.0
        energy = np.mean(librosa.feature.rms(y=y))

        non_silent_clips = librosa.effects.split(y, top_db=30)
        total_duration_sec = librosa.get_duration(y=y, sr=sr)
        if total_duration_sec == 0: return None  # لا يوجد صوت

        silent_duration_sec = total_duration_sec - sum([(e - s) / sr for s, e in non_silent_clips])
        silence_percentage = (silent_duration_sec / total_duration_sec)
        num_pauses = len(non_silent_clips) - 1
        avg_pause_duration = (silent_duration_sec / num_pauses) if num_pauses > 0 else 0.0

    except Exception as e:
        print(f"!!! خطأ أثناء تحليل Librosa: {e} !!!")
        return None

    # ... (بقية كود Whisper) ...
    progress_bar.progress(30, text="... [صوتي]: جاري تحليل المؤشرات اللغوية (Whisper ASR) ...")
    try:
        result = whisper_model.transcribe(TEMP_AUDIO_PATH, language="ar", fp16=False)
        transcript = result['text']
        words = transcript.split()
        print(f"... [صوتي]: النص المستخرج: {transcript[:50]}...")
    except Exception as e:
        words = []
        transcript = ""
        print(f"!!! فشل في عملية ASR (Whisper): {e}.")

    duration_min = total_duration_sec / 60
    speech_rate = (len(words) / duration_min) if duration_min > 0 else 0.0
    word_repetition_count = 0
    if len(words) > 1:
        for i in range(len(words) - 1):
            if words[i].lower() == words[i + 1].lower():
                word_repetition_count += 1
    avg_word_length = (sum(len(w) for w in words) / len(words)) if len(words) > 0 else 0.0

    if os.path.exists(TEMP_AUDIO_PATH): os.remove(TEMP_AUDIO_PATH)

    return {
        'speech_rate (wpm)': speech_rate, 'avg_pause_duration (sec)': avg_pause_duration,
        'silence_percentage': silence_percentage, 'word_repetition_count': word_repetition_count,
        'pitch_variation (Hz)': pitch_variation, 'avg_word_length': avg_word_length,
        'energy': energy, 'transcript': transcript  # إضافة النص للواجهة
    }


def analyze_visual_features(video_path, progress_bar):
    """ تستخرج مؤشرات العاطفة من الفيديو """
    progress_bar.progress(60, text="... [مرئي]: جاري تحليل مؤشرات الفيديو (العواطف) ...")
    cap = None  # تعريف المتغير خارج الـ try
    try:
        cap = cv2.VideoCapture(video_path)
    except Exception as e:
        print(f"!!! خطأ في فتح ملف الفيديو: {e} !!!")
        return None

    emotions_list = []

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = np.linspace(0, total_frames - 1, 30, dtype=int) if total_frames > 30 else np.arange(
            total_frames)

        for i, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret: continue

            try:
                result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False, silent=True)
                if isinstance(result, list) and len(result) > 0:
                    emotions_list.append(result[0]['dominant_emotion'])
            except Exception as e:
                pass  # تجاهل الإطارات الفاشلة

            progress_bar.progress(60 + int((i / len(frame_indices)) * 30),
                                  text=f"... [مرئي]: تحليل الإطار {i+1}/{len(frame_indices)} ...")

    finally:
        # (جديد) التأكد من إغلاق الفيديو دائمًا
        if cap:
            cap.release()

    if not emotions_list:
        # ... (بقية الكود كما هو) ...
        print("!!! [مرئي]: تحذير: لم يتم اكتشاف أي وجوه أو عواطف. !!!")
        return {
            'emotion_neutral_pct': 1.0, 'emotion_joy_pct': 0.0,
            'emotion_sad_pct': 0.0, 'emotion_anger_pct': 0.0,
            'emotion_surprise_pct': 0.0
        }

    total_detections = len(emotions_list)
    emotion_counts = pd.Series(emotions_list).value_counts()

    return {
        'emotion_neutral_pct': emotion_counts.get('neutral', 0) / total_detections,
        'emotion_joy_pct': emotion_counts.get('happy', 0) / total_detections,
        'emotion_sad_pct': emotion_counts.get('sad', 0) / total_detections,
        'emotion_anger_pct': emotion_counts.get('angry', 0) / total_detections,
        'emotion_surprise_pct': emotion_counts.get('surprise', 0) / total_detections
    }

def analyze_visual_features(video_path, progress_bar):
    """ تستخرج مؤشرات العاطفة من الفيديو """
    progress_bar.progress(60, text="... [مرئي]: جاري تحليل مؤشرات الفيديو (العواطف) ...")
    try:
        cap = cv2.VideoCapture(video_path)
    except Exception as e:
        print(f"!!! خطأ في فتح ملف الفيديو: {e} !!!")
        return None

    emotions_list = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # تحليل 30 إطاراً موزعة بالتساوي
    frame_indices = np.linspace(0, total_frames - 1, 30, dtype=int) if total_frames > 30 else np.arange(total_frames)

    for i, frame_idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret: continue

        try:
            result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False, silent=True)
            if isinstance(result, list) and len(result) > 0:
                emotions_list.append(result[0]['dominant_emotion'])
        except Exception as e:
            pass  # تجاهل الإطارات الفاشلة

        progress_bar.progress(60 + int((i / len(frame_indices)) * 30),
                              text=f"... [مرئي]: تحليل الإطار {i+1}/{len(frame_indices)} ...")

    cap.release()

    if not emotions_list:
        print("!!! [مرئي]: تحذير: لم يتم اكتشاف أي وجوه أو عواطف. !!!")
        return {
            'emotion_neutral_pct': 1.0, 'emotion_joy_pct': 0.0,
            'emotion_sad_pct': 0.0, 'emotion_anger_pct': 0.0,
            'emotion_surprise_pct': 0.0
        }

    total_detections = len(emotions_list)
    emotion_counts = pd.Series(emotions_list).value_counts()

    return {
        'emotion_neutral_pct': emotion_counts.get('neutral', 0) / total_detections,
        'emotion_joy_pct': emotion_counts.get('happy', 0) / total_detections,
        'emotion_sad_pct': emotion_counts.get('sad', 0) / total_detections,
        'emotion_anger_pct': emotion_counts.get('angry', 0) / total_detections,
        'emotion_surprise_pct': emotion_counts.get('surprise', 0) / total_detections
    }


# --- 3. الدالة الرئيسية للتنبؤ ---

def predict_alzheimer_from_video(video_path, progress_bar):
    """
    الدالة الرئيسية التي تجمع كل المؤشرات وتتنبأ بالنتيجة.
    """

    audio_features = analyze_audio_features(video_path, progress_bar)
    if audio_features is None: return "فشل تحليل الصوت.", None, None ,None

    transcript = audio_features.pop('transcript')  # إزالة النص قبل إرساله للنموذج

    visual_features = analyze_visual_features(video_path, progress_bar)
    if visual_features is None: return "فشل تحليل الفيديو.", None, None ,None

    all_features = {**audio_features, **visual_features}

    try:
        # ترتيب المؤشرات بنفس الترتيب الذي تدرب عليه النموذج
        input_df = pd.DataFrame([all_features])[feature_names]
    except Exception as e:
        print(f"!!! خطأ: مؤشر مفقود أو خطأ في الترتيب: {e} !!!")
        return "خطأ في تجهيز البيانات.", None, None

    progress_bar.progress(95, text="... جاري إجراء التنبؤ النهائي ...")

    # إجراء التنبؤ
    prediction_encoded = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)

    # تحويل التنبؤ الرقمي إلى الاسم
    prediction_label = encoder.inverse_transform(prediction_encoded)[0]

    # تجهيز قاموس الاحتماليات
    probabilities = prediction_proba[0]
    classes = encoder.classes_
    proba_dict = {classes[i]: probabilities[i] for i in range(len(classes))}

    progress_bar.progress(100, text="اكتمل التحليل!")

    return prediction_label, proba_dict, input_df, transcript