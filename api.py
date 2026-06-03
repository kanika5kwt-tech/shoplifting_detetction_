import cv2, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, os, time, json, uuid, shutil
from transformers import VideoMAEModel, VideoMAEImageProcessor
from ultralytics import YOLO
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# ══════════════════════════════════════════════════════════════
# ✅ PATHS
# ══════════════════════════════════════════════════════════════
BASE_DIR       = os.path.expanduser('~/shoplifting_project')
BEST_PATH      = os.path.join(BASE_DIR, 'models', 'best_videomae_bilstm.pt')
THRESHOLD_PATH = os.path.join(BASE_DIR, 'threshold.json')
TEMP_DIR       = os.path.join(BASE_DIR, 'temp')
os.makedirs(TEMP_DIR, exist_ok=True)

# ── Params ────────────────────────────────────────────────────
FRAME_SIZE         = 224
NUM_FRAMES         = 16
SUSP_THRESH        = 0.60
SCORE_UPDATE_EVERY = 16

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'\n  Device: {device}')

with open(THRESHOLD_PATH) as f:
    THRESHOLD = json.load(f)['threshold']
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


# ── Load Models Once at Startup ───────────────────────────────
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

print('\n  ✅ All models ready! Starting API...\n')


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


def draw_final_result(frame, predicted):
    h, w    = frame.shape[:2]
    ov      = frame.copy()
    is_shop = (predicted == 'Shoplifting')
    color   = (0, 30, 220) if is_shop else (20, 160, 20)
    cv2.rectangle(ov, (0, h - 80), (w, h), color, -1)
    cv2.addWeighted(ov, 0.8, frame, 0.2, 0, frame)
    line1 = '!!! SHOPLIFTING DETECTED !!!' if is_shop else 'NO SHOPLIFTING — Normal Activity'
    cv2.putText(frame, line1, (16, h - 40),
                cv2.FONT_HERSHEY_DUPLEX, 0.72, (255, 255, 255), 1, cv2.LINE_AA)


def draw_alert_banner(frame, prob, W):
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (W, 52), (0, 0, 160), -1)
    cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)
    cv2.putText(frame, f'!!! SHOPLIFTING DETECTED — {prob*100:.0f}% confidence !!!',
                (8, 34), cv2.FONT_HERSHEY_DUPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)


# ── Core Processing Function ──────────────────────────────────
def process_video_file(input_path: str, output_path: str):
    cap = cv2.VideoCapture(input_path)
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

    if total_frames < NUM_FRAMES:
        raise ValueError(f'Video too short: {total_frames} frames (min {NUM_FRAMES} needed)')

    # Final prediction
    final_prob      = predict_frames(all_frames)
    final_predicted = 'Shoplifting' if final_prob >= THRESHOLD else 'Normal'

    # Sliding window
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
            draw_final_result(ann, final_predicted)

        out.write(ann)

    out.release()
    return final_predicted, final_prob, total_frames, fps


# ══════════════════════════════════════════════════════════════
# FASTAPI APP
# ══════════════════════════════════════════════════════════════
app = FastAPI(
    title       = "Shoplifting Detection API",
    description = "Upload a video → get prediction + annotated output video",
    version     = "1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message"   : "Shoplifting Detection API is running! 🚀",
        "endpoints" : {
            "POST /predict"      : "Upload video → JSON result only",
            "POST /predict/video": "Upload video → annotated video file",
            "GET  /health"       : "API health check"
        }
    }


@app.get("/health")
def health():
    return {
        "status"   : "ok",
        "device"   : device,
        "threshold": THRESHOLD,
        "gpu"      : torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    }


@app.post("/predict")
async def predict_json(file: UploadFile = File(...)):
    """Upload video → returns JSON with prediction + confidence"""

    if not file.filename.endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="Only video files supported: mp4, avi, mov, mkv")

    job_id     = str(uuid.uuid4())[:8]
    input_path = os.path.join(TEMP_DIR, f'{job_id}_input.mp4')
    output_path = os.path.join(TEMP_DIR, f'{job_id}_output.mp4')

    # Save uploaded file
    with open(input_path, 'wb') as f:
        f.write(await file.read())

    try:
        t0 = time.time()
        predicted, prob, total_frames, fps = process_video_file(input_path, output_path)
        elapsed = round(time.time() - t0, 2)

        return JSONResponse({
            "job_id"          : job_id,
            "filename"        : file.filename,
            "prediction"      : predicted,
            "confidence_pct"  : round(prob * 100, 1),
            "shoplifting_prob": round(prob, 4),
            "threshold"       : THRESHOLD,
            "alert"           : predicted == "Shoplifting",
            "total_frames"    : total_frames,
            "fps"             : round(fps, 1),
            "duration_sec"    : round(total_frames / fps, 1),
            "processing_time" : f"{elapsed}s",
            "device"          : device,
            "video_url"       : f"/predict/download/{job_id}"
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if os.path.exists(input_path):
            os.remove(input_path)


@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    """Upload video → returns annotated output video file"""

    if not file.filename.endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="Only video files supported: mp4, avi, mov, mkv")

    job_id      = str(uuid.uuid4())[:8]
    input_path  = os.path.join(TEMP_DIR, f'{job_id}_input.mp4')
    output_path = os.path.join(TEMP_DIR, f'{job_id}_output.mp4')

    with open(input_path, 'wb') as f:
        f.write(await file.read())

    try:
        process_video_file(input_path, output_path)
        return FileResponse(
            output_path,
            media_type = 'video/mp4',
            filename   = f'shoplifting_result_{job_id}.mp4'
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if os.path.exists(input_path):
            os.remove(input_path)


@app.get("/predict/download/{job_id}")
def download_result(job_id: str):
    """Download annotated video by job_id"""
    output_path = os.path.join(TEMP_DIR, f'{job_id}_output.mp4')
    if not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Video not found or expired")
    return FileResponse(
        output_path,
        media_type = 'video/mp4',
        filename   = f'shoplifting_result_{job_id}.mp4'
    )


# ══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000, reload=False)