"""Demo: อัปโหลด/อัดเสียงแล้วให้โมเดลบอกว่าเป็นเสียงคนจริงหรือเสียง AI
ใช้: python 04_demo.py   แล้วเปิด URL ที่แสดง (ปกติ http://127.0.0.1:7860)
"""
import joblib
import numpy as np
from common import load_audio, prepare, extract_features

MODEL_PATH = "results/model.joblib"
model = joblib.load(MODEL_PATH)


def predict(path, simulate_phone=False):
    y = load_audio(path)
    y = prepare(y, "phone" if simulate_phone else "clean", np.random.default_rng(0))
    p_ai = float(model.predict_proba(extract_features(y).reshape(1, -1))[0, 1])
    label = "AI (เสียงสังเคราะห์)" if p_ai >= 0.5 else "เสียงมนุษย์"
    return p_ai, label


if __name__ == "__main__":
    import gradio as gr

    def run(audio_path, simulate_phone):
        if audio_path is None:
            return "กรุณาอัปโหลดหรืออัดเสียงก่อน", {}
        p_ai, label = predict(audio_path, simulate_phone)
        return label, {"AI": p_ai, "Human": 1 - p_ai}

    gr.Interface(
        fn=run,
        inputs=[
            gr.Audio(sources=["upload", "microphone"], type="filepath", label="ไฟล์เสียง"),
            gr.Checkbox(label="จำลองว่าเสียงนี้ผ่านสายโทรศัพท์ก่อนตรวจ", value=False),
        ],
        outputs=[gr.Text(label="ผลการตรวจจับ"), gr.Label(label="ความมั่นใจ")],
        title="ต้นแบบตรวจจับเสียง AI vs เสียงมนุษย์ (ภาษาไทย)",
        description="ต้นแบบขนาดเล็กเพื่อสาธิตแนวคิด เทรนจากเสียงผู้พูดหนึ่งคนกับเสียงสังเคราะห์ ยังไม่ใช่ระบบใช้งานจริง",
    ).launch()
