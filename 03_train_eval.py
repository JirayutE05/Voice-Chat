"""เทรนและประเมินผลตัวตรวจจับเสียง AI ขนาดเล็ก (Baseline: MFCC + Logistic Regression)

  python 03_train_eval.py                      # cross-validation ปกติ ทุกแหล่งเสียง AI
  python 03_train_eval.py --holdout ai_edge    # เทรนโดยไม่เห็น ai_edge แล้วทดสอบกับ ai_edge (วัดการ generalize)

โครง data/:  human/h_###.wav   ai_edge/e_###.wav   ai_clone/c_###.wav  (เลข ### = เลขประโยค)
แบ่ง fold ตาม "เลขประโยค" ประโยคเดียวกันจะไม่อยู่ทั้งชุดเทรนและชุดทดสอบ
"""
import argparse
import glob
import os
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve, ConfusionMatrixDisplay
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import load_audio, prepare, extract_features

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--holdout", default=None, help="ชื่อโฟลเดอร์ AI ที่กันไว้ทดสอบอย่างเดียว เช่น ai_edge")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--out", default="results")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(0)


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))


# ---------- โหลดข้อมูล + สกัด Feature (clean และ phone) ----------
items = []
for d in sorted(glob.glob(os.path.join(args.data, "*"))):
    if not os.path.isdir(d):
        continue
    src = os.path.basename(d)
    label = 0 if src == "human" else 1
    for p in sorted(glob.glob(os.path.join(d, "*.wav"))):
        gid = os.path.splitext(os.path.basename(p))[0].split("_")[-1]
        y = load_audio(p)
        items.append({
            "src": src, "label": label, "gid": gid,
            "clean": extract_features(prepare(y, "clean")),
            "phone": extract_features(prepare(y, "phone", rng)),
        })
sources = sorted({it["src"] for it in items})
print("แหล่งข้อมูล:", {s: sum(it["src"] == s for it in items) for s in sources})
assert "human" in sources and len(sources) >= 2, "ต้องมีโฟลเดอร์ human และอย่างน้อย 1 โฟลเดอร์เสียง AI"
if args.holdout:
    assert args.holdout in sources and args.holdout != "human", f"ไม่พบ {args.holdout}"
    assert len(sources) >= 3, "โหมด holdout ต้องมีเสียง AI อย่างน้อย 2 แหล่ง (1 แหล่งไว้เทรน 1 แหล่งไว้ทดสอบ)"

train_src = [s for s in sources if s != args.holdout]
test_src = ["human", args.holdout] if args.holdout else sources

groups = np.array([it["gid"] for it in items])
uniq = np.unique(groups)
n_splits = min(args.folds, len(uniq))
gkf = GroupKFold(n_splits=n_splits)

res = {c: {"y": [], "s": []} for c in ("clean", "phone")}
for tr_g_idx, te_g_idx in gkf.split(uniq, groups=uniq):
    tr_g, te_g = set(uniq[tr_g_idx]), set(uniq[te_g_idx])
    Xtr, ytr = [], []
    for it in items:
        if it["gid"] in tr_g and it["src"] in train_src:
            for c in ("clean", "phone"):  # เทรนด้วยทั้งเสียงปกติและเสียงผ่านสาย (augmentation)
                Xtr.append(it[c]); ytr.append(it["label"])
    m = make_model().fit(np.array(Xtr), np.array(ytr))
    for it in items:
        if it["gid"] in te_g and it["src"] in test_src:
            for c in ("clean", "phone"):
                res[c]["y"].append(it["label"])
                res[c]["s"].append(m.predict_proba(it[c].reshape(1, -1))[0, 1])

# ---------- สรุปผล ----------
title = f"hold-out {args.holdout}" if args.holdout else "cross-validation (ทุกแหล่ง)"
print(f"\n=== ผลลัพธ์: {title} | train: {train_src} | test: {test_src} ===")
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
rows = []
for ax, c in zip(axes, ("clean", "phone")):
    y = np.array(res[c]["y"]); s = np.array(res[c]["s"])
    pred = (s >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc = (tp + tn) / cm.sum()
    far = fn / max(fn + tp, 1)   # เสียง AI หลุดผ่าน (พลาด)
    frr = fp / max(fp + tn, 1)   # คนจริงถูกสงสัย
    rows.append((c, eer(y, s), acc, far, frr, cm))
    ConfusionMatrixDisplay(cm, display_labels=["Human", "AI"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"{'เสียงปกติ' if c == 'clean' else 'เสียงผ่านสาย (จำลอง)'}")
fig.suptitle(title)
fig.tight_layout()
fig.savefig(os.path.join(args.out, f"confusion_{args.holdout or 'cv'}.png"), dpi=150)

print(f"{'เงื่อนไข':8s} {'EER':>7s} {'Acc':>7s} {'AI หลุดผ่าน':>12s} {'คนจริงโดนสงสัย':>16s}")
for c, e, acc, far, frr, cm in rows:
    print(f"{c:8s} {e*100:6.1f}% {acc*100:6.1f}% {far*100:11.1f}% {frr*100:15.1f}%")
    print("  confusion [[TN FP],[FN TP]] =", cm.tolist())

# ---------- เทรนโมเดลสุดท้ายด้วยข้อมูลทั้งหมด สำหรับ Demo ----------
Xall, yall = [], []
for it in items:
    for c in ("clean", "phone"):
        Xall.append(it[c]); yall.append(it["label"])
final = make_model().fit(np.array(Xall), np.array(yall))
joblib.dump(final, os.path.join(args.out, "model.joblib"))
print("\nบันทึกโมเดลที่", os.path.join(args.out, "model.joblib"))
print("หมายเหตุ: ข้อมูลน้อยและเป็นผู้พูดคนเดียว ตัวเลขนี้ใช้สาธิตวิธีการ ไม่ใช่ผลวิจัยที่สรุปได้")
