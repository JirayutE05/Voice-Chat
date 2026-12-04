"""อัดเสียงของคุณอ่านประโยคจาก sentences_th.txt -> data/human/h_001.wav ...
ใช้: python 01_record.py            (อัดทั้งหมด)
     python 01_record.py --start 12  (อัดต่อจากประโยคที่ 12)
ถ้าไม่อยากใช้สคริปต์นี้ ให้อัดด้วยมือถือแล้วตั้งชื่อ h_001.wav, h_002.wav ... ตามลำดับประโยค วางใน data/human/
"""
import argparse
import os
import sounddevice as sd
import soundfile as sf

SR = 16000

ap = argparse.ArgumentParser()
ap.add_argument("--start", type=int, default=1)
ap.add_argument("--seconds", type=float, default=7.0, help="ความยาวที่อัดต่อประโยค")
args = ap.parse_args()

sentences = [l.strip() for l in open("sentences_th.txt", encoding="utf-8") if l.strip()]
os.makedirs("data/human", exist_ok=True)
n = len(sentences)

print("เคล็ดลับ: อัดในห้องเงียบ ใช้ไมค์ตัวเดียวและระยะห่างเท่าเดิมตลอด พูดด้วยน้ำเสียงปกติ")
for i, s in enumerate(sentences, 1):
    if i < args.start:
        continue
    path = f"data/human/h_{i:03d}.wav"
    while True:
        cmd = input(f"\n[{i}/{n}] อ่านประโยคนี้:\n  {s}\nกด Enter เพื่อเริ่มอัด (q = ออก): ").strip().lower()
        if cmd == "q":
            raise SystemExit
        audio = sd.rec(int(args.seconds * SR), samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        sf.write(path, audio, SR)
        sd.play(audio, SR)
        sd.wait()
        ok = input("เก็บไหม? (Enter = เก็บ, r = อัดใหม่): ").strip().lower()
        if ok != "r":
            break
print("\nเสร็จแล้ว ไฟล์อยู่ที่ data/human/")
