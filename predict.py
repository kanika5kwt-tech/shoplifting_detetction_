import cv2, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, os, time, json
from transformers import VideoMAEModel, VideoMAEImageProcessor
from ultralytics import YOLO
from PIL import Image

# ══════════════════════════════════════════════════════════════
# ✅ SIRF YEH PATHS CHANGE KARO — BAAKI KUCH MAT CHHUO
# ══════════════════════════════════════════════════════════════
BASE_DIR       = os.path.expanduser('~/shoplifting_project')
VIDEO_PATH  = os.path.expanduser('~/shoplifting_project/dataset/Normal/Normal (2).mp4') # apna video yahan
OUTPUT_PATH    = os.path.expanduser('~/shoplifting_project/results/output.mp4')
TRUE_LABEL     = "Normal"  # 'Normal' ya 'Shoplifting' agar pata hai, warna None
# ══════════════════════════════════════════════════════════════

BEST_PATH      = os.path.join(BASE_DIR, 'models', 'best_videomae_bilstm.pt')
THRESHOLD_PATH = os.path.join(BASE_DIR, 'threshold.json')

# ── Params ────────────────────────────────────────────────────
FRAME_SIZE         = 224
NUM_FRAMES         = 16
SUSP_THRESH        = 0.60
SCORE_UPDATE_EVERY = 16a

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'  Device: {device}')

if os.path.exists(THRESHOLD_PATH):
    with open(THRESHOLD_PATH) as f:
        THRESHOLD = json.load(f)['threshold']
else:
    THRESHOLD = 0.75
    print('  ⚠️  threshold.json not found, using 0.75')
print(f'  Threshold: {THRESHOLD:.2f}')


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


# ── Load Models ───────────────────────────────────────────────
print('\n  Loading models...')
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
    """16 evenly spaced frames → shoplifting probability."""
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
    if final_decided:
        label = 'SHOPLIFTING' if prob >= THRESHOLD else 'Normal'
    else:
        label = 'Analyzing...'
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


# ══════════════════════════════════════════════════════════════
# MAIN PROCESSING
# ══════════════════════════════════════════════════════════════
print(f'\n  Processing: {os.path.basename(VIDEO_PATH)}')

if not os.path.exists(VIDEO_PATH):
    print(f'  ❌ Video not found: {VIDEO_PATH}')
    print('     VIDEO_PATH sahi karo file ke upar aur dobara run karo.')
else:
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    N   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f'  Video: {W}x{H}  {fps:.0f}fps  {N} frames  ({N/fps:.1f}s)')

    out = cv2.VideoWriter(OUTPUT_PATH,
                          cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))

    # Saare frames padho
    all_frames = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        all_frames.append(frame)
    cap.release()
    total_frames = len(all_frames)

    # STEP 1: Poori video pe final prediction
    print('  Running final prediction on full video...')
    final_prob      = predict_frames(all_frames)
    final_predicted = 'Shoplifting' if final_prob >= THRESHOLD else 'Normal'
    print(f'  Final score: {final_prob*100:.1f}%  →  {final_predicted}')

    # STEP 2: Sliding window scores for display
    print('  Building per-frame scores for display...')
    frame_scores = {}
    for fi in range(NUM_FRAMES, total_frames, SCORE_UPDATE_EVERY):
        window_sec  = 5
        window_size = int(window_sec * fps)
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

    # STEP 3: Video banao with overlays
    result_start_f = max(0, total_frames - int(5.0 * fps))
    t0 = time.time()

    for fi, frame in enumerate(all_frames):
        ann = frame.copy()

        cur_prob      = float(score_array[fi])
        final_decided = (fi >= result_start_f)

        # YOLO person boxes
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
            draw_final_result(ann, final_predicted, TRUE_LABEL)

        out.write(ann)

        if fi % 50 == 0:
            print(f'  Writing frame {fi}/{total_frames}  ({fi/total_frames*100:.0f}%)', end='\r')

    out.release()
    elapsed = time.time() - t0

    print('\n')
    print('=' * 55)
    print('  FINAL RESULT')
    print('=' * 55)
    print(f'  Video      : {os.path.basename(VIDEO_PATH)}')
    print(f'  Prediction : {final_predicted}')
    print(f'  Confidence : {final_prob*100:.1f}%')
    if TRUE_LABEL:
        correct = final_predicted == TRUE_LABEL
        print(f'  True label : {TRUE_LABEL}')
        print(f'  Correct    : {"✅ YES" if correct else "❌ NO"}')
    print(f'  Time       : {elapsed:.1f}s')
    print(f'  Output     : {OUTPUT_PATH}')
    print('=' * 55)
    print()
    print('  ✅ Done! Output video results/ folder mein save ho gaya.')