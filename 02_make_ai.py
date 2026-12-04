"""สร้างเสียง AI จากประโยคชุดเดียวกับที่คุณอัด (ใช้ข้อความเดียวกัน เพื่อไม่ให้โมเดลแยกจากเนื้อหา)

  python 02_make_ai.py edge                 -> data/ai_edge/e_001.wav ...   (เสียง TTS สำเร็จรูป ไม่ใช่เสียงคุณ)
  python 02_make_ai.py clone --ref 1        -> data/ai_clone/c_001.wav ...  (โคลนเสียงของคุณเองด้วย F5-TTS-Thai)

ข้อควรระวัง:
- clone: ใช้โคลนเสียงของตัวเองหรือคนที่ยินยอมเท่านั้น
- ref = เลขประโยคที่คุณอัดไว้ ใช้เป็นเสียงต้นแบบ (แนะนำคลิปที่ชัด ยาว 5-10 วินาที ไม่มีเสียงรบกวน)
- edge ใช้บริการ Edge TTS ผ่านไลบรารีไม่เป็นทางการ เหมาะกับต้นแบบ ถ้าจะทำจริงควรใช้ Azure Speech หรือ TTS ของบริษัท
"""
import argparse
import asyncio
import os
import librosa
import soundfile as sf

SR = 16000
sentences = [l.strip() for l in open("sentences_th.txt", encoding="utf-8") if l.strip()]

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["edge", "clone"])
ap.add_argument("--voice", default="th-TH-NiwatNeural", help="เฉพาะ edge (ดูรายชื่อ: edge-tts --list-voices)")
ap.add_argument("--ref", type=int, default=1, help="เฉพาะ clone: เลขประโยคที่ใช้เป็นเสียงต้นแบบ")
args = ap.parse_args()


def to_16k_wav(src, dst):
    y, _ = librosa.load(src, sr=SR, mono=True)
    sf.write(dst, y, SR)


if args.mode == "edge":
    import edge_tts

    out_dir = "data/ai_edge"
    os.makedirs(out_dir, exist_ok=True)

    async def run():
        for i, s in enumerate(sentences, 1):
            mp3 = f"{out_dir}/_tmp.mp3"
            await edge_tts.Communicate(s, args.voice).save(mp3)
            to_16k_wav(mp3, f"{out_dir}/e_{i:03d}.wav")
            print(f"edge {i}/{len(sentences)}")
        os.remove(f"{out_dir}/_tmp.mp3")

    asyncio.run(run())

else:
    from f5_tts_th.tts import TTS

    ref_audio = f"data/human/h_{args.ref:03d}.wav"
    if not os.path.exists(ref_audio):
        raise SystemExit(f"ไม่พบ {ref_audio} (ต้องอัดเสียงด้วย 01_record.py ก่อน)")
    ref_text = sentences[args.ref - 1]
    out_dir = "data/ai_clone"
    os.makedirs(out_dir, exist_ok=True)
    tts = TTS(model="v1")
    for i, s in enumerate(sentences, 1):
        wav = tts.infer(ref_audio=ref_audio, ref_text=ref_text, gen_text=s, step=32, cfg=2.0, speed=1.0)
        tmp = f"{out_dir}/_tmp.wav"
        sf.write(tmp, wav, 24000)
        to_16k_wav(tmp, f"{out_dir}/c_{i:03d}.wav")
        print(f"clone {i}/{len(sentences)}")
    os.remove(f"{out_dir}/_tmp.wav")

print("เสร็จแล้ว ->", out_dir)
