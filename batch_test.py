import cv2, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, os, time, json
from transformers import VideoMAEModel, VideoMAEImageProcessor
from ultralytics import YOLO
from PIL import Image

# ══════════════════════════════════════════════════════════════
BASE_DIR       = os.path.expanduser('~/shoplifting_project')
NORMAL_DIR     = os.path.join(BASE_DIR, 'dataset', 'Normal')
SHOP_DIR       = os.path.join(BASE_DIR, 'dataset', 'Shoplifting')
OUTPUT_DIR     = os.path.join(BASE_DIR, 'results')
BEST_PATH      = os.path.join(BASE_DIR, 'models', 'best_videomae_bilstm.pt')
THRESHOLD_PATH = os.path.join(BASE_DIR, 'threshold.json')
# ══════════════════════════════════════════════════════════════

FRAME_SIZE         = 224
NUM_FRAMES         = 16
SUSP_THRESH        = 0.60
SCORE_UPDATE_EVERY = 16

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'  Device: {device}')

with open(THRESHOLD_PATH) as f:
    THRESHOLD = json.load(f)['threshold']
print(f'  Threshold: {THRESHOLD:.2f}')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Model Definition ──────────────────────────────────────────
class AttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Linear(dim, 1)
    def forward(self, x):
        w = F.softmax(self.attn(x).squeeze(-1), dim=-1)
        return (w.unsqueeze(-1) * x).sum(dim=1), w


class VideoMAEBiLSTM(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=256, num_layers=2, dropout=0.6):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.proj       = nn.Linear(input_dim, 512)
        self.lstm       = nn.LSTM(
            input_size=512, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        lstm_out = hidden_dim * 2
        self.attn = AttentionPooling(lstm_out)
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_out),
            nn.Linear(lstm_out, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 2)
        )
    def forward(self, x):
        x = self.input_norm(x)
        x = self.proj(x)
        out, _ = self.lstm(x)
        ctx, w = self.attn(out)
        return self.head(ctx), w


# ── Load Models (ek baar) ─────────────────────────────────────
print('\n  Loading models (sirf ek baar)...')
print('  VideoMAE...', end=' ', flush=True)
processor = VideoMAEImageProcessor.from_pretrained('MCG-NJU/videomae-base')
vmae      = VideoMAEModel.from_pretrained('MCG-NJU/videomae-base').to(device)
vmae.eval()
print('✅')

print('  BiLSTM...', end=' ', flush=True)
bilstm = VideoMAEBiLSTM().to(device)
ckpt   = torch.load(BEST_PATH, map_location=device, weights_only=False)
bilstm.load_state_dict(ckpt['state'])
bilstm.eval()
print(f'✅  (epoch {ckpt["epoch"]}, val_acc={ckpt["val_acc"]*100:.1f}%)')

print('  YOLOv8x...', end=' ', flush=True)
yolo = YOLO('yolov8x.pt')
yolo.fuse()
print('✅')


# ── Inference ─────────────────────────────────────────────────
@torch.no_grad()
def predict_frames(frames_bgr_list):
    total = len(frames_bgr_list)
    idxs  = np.linspace(0, total - 1, NUM_FRAMES, dtype=int)
    pils  = []
    for i in idxs:
        rgb = cv2.cvtColor(frames_bgr_list[i], cv2.COLOR_BGR2RGB)
        pils.append(Image.fromarray(cv2.resize(rgb, (FRAME_SIZE, FRAME_SIZE))))
    inputs    = processor(images=pils, return_tensors='pt')
    pv        = inputs['pixel_values'].to(device)
    hidden    = vmae(pixel_values=pv).last_hidden_state.squeeze(0)
    tpf       = hidden.shape[0] // NUM_FRAMES
    per_frame = hidden.view(NUM_FRAMES, tpf, 768).mean(dim=1)
    logits, _ = bilstm(per_frame.unsqueeze(0).to(device))
    return F.softmax(logits, dim=-1)[0][1].item()


# ── Drawing Helpers ───────────────────────────────────────────
def draw_score_bar(frame, prob, final_decided):
    bar_w  = 220
    filled = int(bar_w * min(prob, 1.0))
    color  = (0, 30, 220)  if prob >= THRESHOLD  else \
             (0, 200, 255) if prob >= SUSP_THRESH else \
             (30, 200, 30)
    cv2.rectangle(frame, (10, 10), (10 + bar_w, 30), (40, 40, 40), -1)
    if filled > 0:
        cv2.rectangle(frame, (10, 10), (10 + filled, 30), color, -1)
    label = ('SHOPLIFTING' if prob >= THRESHOLD else 'Normal') if final_decided else 'Analyzing...'
    cv2.putText(frame, f'{label}  {prob*100:.0f}%',
                (240, 25), cv2.FONT_HERSHEY_DUPLEX, 0.55, color, 1, cv2.LINE_AA)


def draw_final_result(frame, predicted, true_label):
    h, w    = frame.shape[:2]
    ov      = frame.copy()
    is_shop = (predicted == 'Shoplifting')
    color   = (0, 30, 220) if is_shop else (20, 160, 20)
    cv2.rectangle(ov, (0, h - 100), (w, h), color, -1)
    cv2.addWeighted(ov, 0.8, frame, 0.2, 0, frame)
    line1 = '!!! SHOPLIFTING DETECTED !!!' if is_shop else 'NO SHOPLIFTING — Normal Activity'
    cv2.putText(frame, line1, (16, h - 65),
                cv2.FONT_HERSHEY_DUPLEX, 0.72, (255, 255, 255), 1, cv2.LINE_AA)
    if true_label:
        correct = predicted == true_label
        icon    = 'CORRECT' if correct else 'WRONG'
        cv2.putText(frame, f'{icon}  |  True: {true_label}',
                    (16, h - 30), cv2.FONT_HERSHEY_DUPLEX, 0.58,
                    (200, 255, 200) if correct else (200, 200, 255), 1, cv2.LINE_AA)


def draw_alert_banner(frame, prob, W):
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (W, 52), (0, 0, 160), -1)
    cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)
    cv2.putText(frame, f'!!! SHOPLIFTING DETECTED — {prob*100:.0f}% confidence !!!',
                (8, 34), cv2.FONT_HERSHEY_DUPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)


# ── Process One Video ─────────────────────────────────────────
def process_video(video_path, true_label):
    base_name  = os.path.splitext(os.path.basename(video_path))[0]
    safe_name  = base_name.replace(' ', '_').replace('(', '').replace(')', '')
    output_path = os.path.join(OUTPUT_DIR, f'{safe_name}_output.mp4')

    if os.path.exists(output_path) and os.path.getsize(output_path) > 50_000:
        print(f'  ⏭️  Already done: {base_name}')
        return None, None

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path,
                          cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))

    all_frames = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        all_frames.append(frame)
    cap.release()
    total_frames = len(all_frames)

    # Final prediction
    final_prob      = predict_frames(all_frames)
    final_predicted = 'Shoplifting' if final_prob >= THRESHOLD else 'Normal'

    # Sliding window scores
    frame_scores = {}
    for fi in range(NUM_FRAMES, total_frames, SCORE_UPDATE_EVERY):
        window_size = int(5 * fps)
        start_fi    = max(0, fi - window_size)
        window      = all_frames[start_fi:fi + 1]
        if len(window) >= NUM_FRAMES:
            frame_scores[fi] = predict_frames(window)

    score_array = np.zeros(total_frames)
    last_score  = 0.0
    for fi in range(total_frames):
        if fi in frame_scores:
            last_score = frame_scores[fi]
        score_array[fi] = last_score

    result_start_f = max(0, total_frames - int(5.0 * fps))

    for fi, frame in enumerate(all_frames):
        ann           = frame.copy()
        cur_prob      = float(score_array[fi])
        final_decided = (fi >= result_start_f)

        res = yolo.track(ann, persist=True, tracker='bytetrack.yaml',
                         classes=[0], conf=0.45, verbose=False)
        is_shoplifting = final_decided and (final_predicted == 'Shoplifting')
        box_color = (0, 30, 220)  if is_shoplifting else \
                    (0, 200, 255) if cur_prob >= SUSP_THRESH else \
                    (30, 200, 30)
        if res[0].boxes is not None and res[0].boxes.id is not None:
            for box in res[0].boxes:
                if int(box.cls[0]) != 0: continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(ann, (x1, y1), (x2, y2), box_color, 2)

        draw_score_bar(ann, cur_prob, final_decided)
        if final_decided:
            if final_predicted == 'Shoplifting':
                draw_alert_banner(ann, final_prob, W)
            draw_final_result(ann, final_predicted, true_label)

        out.write(ann)

    out.release()
    return final_predicted, final_prob


# ══════════════════════════════════════════════════════════════
# MAIN — SAARI VIDEOS PROCESS KARO
# ══════════════════════════════════════════════════════════════
all_videos = (
    [(os.path.join(NORMAL_DIR, v), 'Normal')      for v in sorted(os.listdir(NORMAL_DIR))      if v.endswith('.mp4')] +
    [(os.path.join(SHOP_DIR,   v), 'Shoplifting') for v in sorted(os.listdir(SHOP_DIR))         if v.endswith('.mp4')]
)

print(f'\n{"="*60}')
print(f'  BATCH TEST — {len(all_videos)} VIDEOS')
print(f'{"="*60}')

results   = []
t_total   = time.time()

for i, (vpath, true_label) in enumerate(all_videos, 1):
    vname = os.path.basename(vpath)
    print(f'\n[{i:02d}/{len(all_videos)}] 🎬 {vname}  [True: {true_label}]')
    t0 = time.time()

    predicted, prob = process_video(vpath, true_label)

    if predicted is None:
        continue

    correct = (predicted == true_label)
    icon    = '✅' if correct else '❌'
    print(f'  {icon} Predicted: {predicted:<14} Confidence: {prob*100:.1f}%  [{time.time()-t0:.0f}s]')
    results.append({
        'video'    : vname,
        'true'     : true_label,
        'predicted': predicted,
        'correct'  : correct,
        'confidence': round(prob * 100, 1)
    })

# ── Summary ───────────────────────────────────────────────────
print(f'\n{"="*60}')
print('  FINAL SUMMARY')
print(f'{"="*60}')
print(f'  {"Video":<30} {"True":<14} {"Pred":<14} {"Conf":<8}')
print('  ' + '-'*60)

n_correct_n = n_total_n = n_correct_s = n_total_s = 0
for r in results:
    icon = '✅' if r['correct'] else '❌'
    print(f'  {icon} {r["video"]:<28} {r["true"]:<14} {r["predicted"]:<14} {r["confidence"]}%')
    if r['true'] == 'Normal':
        n_total_n += 1
        if r['correct']: n_correct_n += 1
    else:
        n_total_s += 1
        if r['correct']: n_correct_s += 1

total_c = n_correct_n + n_correct_s
total_v = n_total_n + n_total_s

print('  ' + '-'*60)
print(f'\n  Normal accuracy      : {n_correct_n}/{n_total_n} = {n_correct_n/max(n_total_n,1)*100:.1f}%')
print(f'  Shoplifting accuracy : {n_correct_s}/{n_total_s} = {n_correct_s/max(n_total_s,1)*100:.1f}%')
print(f'  Overall accuracy     : {total_c}/{total_v} = {total_c/max(total_v,1)*100:.1f}%')
fp = sum(1 for r in results if r['true'] == 'Normal'      and r['predicted'] == 'Shoplifting')
fn = sum(1 for r in results if r['true'] == 'Shoplifting' and r['predicted'] == 'Normal')
print(f'  False Positives (FP) : {fp}  ← Normal wrongly flagged')
print(f'  False Negatives (FN) : {fn}  ← Shoplifting missed')
print(f'  Total time           : {(time.time()-t_total)/60:.1f} min')
print(f'\n  Output videos        : {OUTPUT_DIR}')
print(f'\n  ✅ Batch test complete!')

# Save results
with open(os.path.join(OUTPUT_DIR, 'batch_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print('  📄 Results saved: results/batch_results.json')