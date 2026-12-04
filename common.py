"""ฟังก์ชันร่วม: โหลดเสียง, จัดรูปแบบ, จำลองสายโทรศัพท์, สกัด Feature"""
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfilt

SR = 16000
MAX_SEC = 6.0  # ตัดเสียงไม่เกิน 6 วินาที (ไม่ pad เพื่อไม่ให้ความยาว/ความเงียบกลายเป็นทางลัดของโมเดล)


def load_audio(path):
    y, sr = sf.read(path, always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def trim_and_cut(y):
    """ตัดความเงียบหัว-ท้าย และจำกัดความยาว (ทำกับทุกไฟล์เหมือนกัน)"""
    y, _ = librosa.effects.trim(y, top_db=30)
    return y[: int(MAX_SEC * SR)]


def normalize(y, target_rms=0.05):
    """ปรับความดังให้เท่ากัน กันโมเดลแยกด้วยความดังแทนลักษณะของเสียง"""
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    return np.clip(y * (target_rms / rms), -1.0, 1.0).astype(np.float32)


def _mulaw_roundtrip(y, mu=255):
    y = np.clip(y, -1, 1)
    c = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    q = np.round((c + 1) / 2 * mu)  # 8 บิต เหมือน G.711 mu-law
    c2 = q / mu * 2 - 1
    return np.sign(c2) * ((1 + mu) ** np.abs(c2) - 1) / mu


def phone_sim(y, rng=None, snr_db=None):
    """จำลองสายโทรศัพท์: 8 kHz, ผ่านแบนด์ 300-3400 Hz, บีบอัด mu-law 8 บิต, เติมเสียงรบกวน
    (เป็นการประมาณ ไม่ใช่ codec จริงอย่าง AMR; อัปเกรดด้วย ffmpeg ได้ภายหลัง)"""
    rng = rng or np.random.default_rng()
    y8 = librosa.resample(y, orig_sr=SR, target_sr=8000)
    sos = butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")
    y8 = sosfilt(sos, y8)
    peak = np.max(np.abs(y8)) + 1e-9
    y8 = _mulaw_roundtrip(y8 / peak) * peak
    out = librosa.resample(y8.astype(np.float32), orig_sr=8000, target_sr=SR)
    snr = snr_db if snr_db is not None else rng.uniform(20, 35)
    p_sig = np.mean(out ** 2) + 1e-12
    noise = rng.normal(0, np.sqrt(p_sig / (10 ** (snr / 10))), size=out.shape)
    return (out + noise).astype(np.float32)


def prepare(y, condition="clean", rng=None):
    """condition = 'clean' หรือ 'phone'"""
    y = trim_and_cut(y)
    if condition == "phone":
        y = phone_sim(y, rng=rng)
    return normalize(y)


def extract_features(y):
    """Feature ขนาดเล็ก: สถิติของ MFCC/delta + พลังงานต่อแถบความถี่ + spectral flatness"""
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=30, n_fft=512, hop_length=160, n_mels=64)
    d = librosa.feature.delta(mfcc)
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=160)) ** 2
    spec = np.log(S + 1e-10).mean(axis=1)
    bands = spec[:256].reshape(32, 8).mean(axis=1)
    flat = librosa.feature.spectral_flatness(S=np.sqrt(S))
    return np.concatenate([
        mfcc.mean(1), mfcc.std(1), d.mean(1), d.std(1),
        bands, [flat.mean(), flat.std()],
    ]).astype(np.float32)
