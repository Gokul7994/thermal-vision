# detect_track_with_features.py
# Multi-person YOLOv8 detection + Kalman tracking with:
# - per-track trails
# - global heatmap overlay
# - FPS counter
# - lost-and-found visualization
# - CSV export of tracks
#
# Requirements:
# pip install ultralytics opencv-python numpy filterpy scipy

import cv2
import os
import time
import csv
import numpy as np
from ultralytics import YOLO
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment
from collections import deque, defaultdict

# -------------------------
# Config (tweak these)
# -------------------------
MODEL_PATH = "runs/detect/thermal_human_detection/weights/best.pt"  # path to your trained model
VIDEO_OUT = "output_tracked_with_features.mp4"
CSV_OUT = "tracks_output.csv"
IOU_MATCH_THRESH = 0.2          # minimum IoU to accept assignment
MAX_MISSES = 15                # frames before removing a track
HEATMAP_DECAY = 0.98           # per-frame decay for heatmap
TRAIL_LENGTH = 50              # points to keep per track trail
HEATMAP_KERNEL = 4           # gaussian kernel size for heat accumulation (odd)
FPS_SMOOTHING = 0.9            # smoothing constant for FPS display
CONF_THRESH = 0.45             # detection confidence threshold
VIDEO_FPS = 20                 # output video fps

# -------------------------
# Helpers
# -------------------------
def create_kf():
    # state: [cx, cy, w, h, vx, vy, vw]  (7 dims)
    kf = KalmanFilter(dim_x=7, dim_z=4)
    kf.x = np.zeros(7)
    kf.F = np.eye(7)
    # simple motion model: position += velocity
    kf.F[0,4] = 1
    kf.F[1,5] = 1
    kf.F[2,6] = 1
    kf.H = np.zeros((4,7))
    kf.H[0,0] = 1  # cx
    kf.H[1,1] = 1  # cy
    kf.H[2,2] = 1  # w
    kf.H[3,3] = 1  # h
    kf.P *= 100.
    kf.R *= 10.
    kf.Q *= 0.01
    return kf

def iou(box1, box2):
    # box format center x,y,w,h
    x1,y1,w1,h1 = box1
    x2,y2,w2,h2 = box2
    a_x1 = x1 - w1/2; a_y1 = y1 - h1/2; a_x2 = x1 + w1/2; a_y2 = y1 + h1/2
    b_x1 = x2 - w2/2; b_y1 = y2 - h2/2; b_x2 = x2 + w2/2; b_y2 = y2 + h2/2
    xi1 = max(a_x1, b_x1); yi1 = max(a_y1, b_y1)
    xi2 = min(a_x2, b_x2); yi2 = min(a_y2, b_y2)
    inter_w = max(0, xi2 - xi1); inter_h = max(0, yi2 - yi1)
    inter = inter_w * inter_h
    areaA = (a_x2 - a_x1) * (a_y2 - a_y1)
    areaB = (b_x2 - b_x1) * (b_y2 - b_y1)
    denom = (areaA + areaB - inter + 1e-6)
    return inter / denom

def draw_trail(img, pts, color):
    if len(pts) > 1:
        for i in range(1, len(pts)):
            cv2.line(img, pts[i-1], pts[i], color, 2)

def gaussian_kernel(size, sigma=0):
    if sigma <= 0:
        sigma = size/6.0
    k = cv2.getGaussianKernel(size, sigma)
    kernel = np.outer(k, k)
    return kernel / kernel.max()

# -------------------------
# Load model
# -------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# -------------------------
# Input path
# -------------------------
path = input("Enter path to thermal image or video: ").strip('"')
if not os.path.exists(path):
    print("[❌] Path not found:", path)
    raise SystemExit()

image_ext = [".jpg", ".jpeg", ".png", ".bmp"]
is_image = any(path.lower().endswith(ext) for ext in image_ext)

# -------------------------
# If image: just detect and save
# -------------------------
if is_image:
    print("[🖼] Running detection on image...")
    res = model.predict(source=path, conf=CONF_THRESH, show=True)
    res[0].save(filename="output_detected.jpg")
    print("[✅] Saved output_detected.jpg")
    raise SystemExit()

# -------------------------
# Video mode: prepare structures
# -------------------------
cap = cv2.VideoCapture(path)
if not cap.isOpened():
    print("[❌] Cannot open video", path)
    raise SystemExit()

ret, frame = cap.read()
if not ret:
    print("[❌] Empty video or cannot read frames")
    raise SystemExit()

H, W = frame.shape[:2]
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(VIDEO_OUT, fourcc, VIDEO_FPS, (W, H))

# trackers: id -> {'kf':KalmanFilter, 'miss':int, 'trail':deque, 'color':(B,G,R)}
trackers = {}
next_id = 0

# heatmap accumulator (float)
heatmap = np.zeros((H, W), dtype=np.float32)
kernel = gaussian_kernel(min(HEATMAP_KERNEL, min(H,W)//2) | 1)  # ensure odd
k_h, k_w = kernel.shape

# trails storage
trails = defaultdict(lambda: deque(maxlen=TRAIL_LENGTH))

# CSV logging
csv_file = open(CSV_OUT, mode='w', newline='')
csv_writer = csv.writer(csv_file)
csv_writer.writerow(['frame', 'track_id', 'cx', 'cy', 'w', 'h'])

# FPS tracking
prev_time = time.time()
fps = 0.0

# lost & found buffer to show removal boxes
removed_buffer = []  # list of tuples (frame_idx, bbox, timestamp)

frame_idx = 0
print("[🎥] Starting detection+tracking... Press ESC to stop.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_idx += 1

    t0 = time.time()

    # 1) Run detection (Ultralytics)
    results = model(frame, conf=CONF_THRESH, verbose=False)
    detections = []
    if results and results[0].boxes is not None:
        # xywh in pixels: ultralytics returns [x_center, y_center, w, h]
        for box in results[0].boxes.xywh.cpu().numpy():
            detections.append(box.tolist())

    # 2) Predict step for all trackers
    active_ids = list(trackers.keys())
    for tid in active_ids:
        trackers[tid]['kf'].predict()
        trackers[tid]['miss'] += 1

    # 3) Associate detections to trackers using IoU via Hungarian
    if len(detections) > 0 and len(trackers) > 0:
        track_ids = list(trackers.keys())
        cost = np.zeros((len(track_ids), len(detections)), dtype=np.float32)
        for i, tid in enumerate(track_ids):
            pred = trackers[tid]['kf'].x[:4]  # cx,cy,w,h
            for j, det in enumerate(detections):
                cost[i, j] = -iou(pred, det)  # use negative for assignment (maximize IoU)

        row, col = linear_sum_assignment(cost)
        assigned_dets = set()
        assigned_tracks = set()

        for r, c in zip(row, col):
            if -cost[r, c] >= IOU_MATCH_THRESH:
                tid = track_ids[r]
                det = detections[c]
                trackers[tid]['kf'].update(det)
                trackers[tid]['miss'] = 0
                # record trail
                cx, cy = int(det[0]), int(det[1])
                trails[tid].append((cx, cy))
                csv_writer.writerow([frame_idx, tid, cx, cy, float(det[2]), float(det[3])])
                assigned_dets.add(c)
                assigned_tracks.add(tid)

        # any unmatched detections -> create new trackers
        for j, det in enumerate(detections):
            if j not in assigned_dets:
                kf = create_kf()
                kf.x[:4] = det
                color = tuple(int(x) for x in np.random.randint(50, 255, size=3).tolist())
                trackers[next_id] = {'kf': kf, 'miss': 0, 'color': color}
                cx, cy = int(det[0]), int(det[1])
                trails[next_id].append((cx, cy))
                csv_writer.writerow([frame_idx, next_id, cx, cy, float(det[2]), float(det[3])])
                next_id += 1

    elif len(detections) > 0 and len(trackers) == 0:
        # no trackers yet, create for all detections
        for det in detections:
            kf = create_kf()
            kf.x[:4] = det
            color = tuple(int(x) for x in np.random.randint(50, 255, size=3).tolist())
            trackers[next_id] = {'kf': kf, 'miss': 0, 'color': color}
            cx, cy = int(det[0]), int(det[1])
            trails[next_id].append((cx, cy))
            csv_writer.writerow([frame_idx, next_id, cx, cy, float(det[2]), float(det[3])])
            next_id += 1

    # 4) Remove trackers with too many misses
    to_remove = []
    for tid in list(trackers.keys()):
        if trackers[tid]['miss'] > MAX_MISSES:
            # store last bbox for visualization (lost and found)
            lastxywh = trackers[tid]['kf'].x[:4].copy()
            to_remove.append((tid, lastxywh))
            del trackers[tid]

    # mark removals with timestamp (for visual)
    for tid, lastxywh in to_remove:
        x, y, w, h = lastxywh
        x1 = int(x - w/2); y1 = int(y - h/2); x2 = int(x + w/2); y2 = int(y + h/2)
        removed_buffer.append((frame_idx, (x1, y1, x2, y2), time.time()))
        # also write removal event to CSV with track_id and negative frame (indicates removed)
        csv_writer.writerow([frame_idx, tid, int(x), int(y), float(w), float(h), "REMOVED"])

    # 5) Update heatmap (decay + add current tracker centers)
    heatmap *= HEATMAP_DECAY
    for tid in trackers:
        cx, cy, w_, h_ = trackers[tid]['kf'].x[:4]
        cx_i = int(np.clip(cx, 0, W-1)); cy_i = int(np.clip(cy, 0, H-1))
        # paint gaussian kernel centered at (cy_i, cx_i)
        kx1 = max(0, cx_i - k_w//2); ky1 = max(0, cy_i - k_h//2)
        kx2 = min(W, cx_i + k_w//2 + 1); ky2 = min(H, cy_i + k_h//2 + 1)
        kkx1 = max(0, k_w//2 - cx_i); kky1 = max(0, k_h//2 - cy_i)
        kkx2 = kkx1 + (kx2 - kx1); kky2 = kky1 + (ky2 - ky1)
        try:
            heatmap[ky1:ky2, kx1:kx2] += kernel[kky1:kky2, kkx1:kkx2]
        except Exception:
            pass

    # 6) Draw trackers, trails, and removed boxes onto frame
    vis = frame.copy()

    # overlay heatmap (normalized to 0..255 then colormap)
    hm = np.clip(heatmap, 0.0, None)
    if hm.max() > 0:
        hm_norm = (hm / hm.max() * 255).astype(np.uint8)
        hm_color = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)
        alpha = 0.45
        vis = cv2.addWeighted(vis, 1 - alpha, hm_color, alpha, 0)

    # draw trail lines for each track
    for tid in trackers:
        pts = list(trails[tid])
        if len(pts) > 0:
            color = trackers[tid]['color']
            draw_trail(vis, pts, color)
        # draw current bbox
        x, y, w_, h_ = trackers[tid]['kf'].x[:4]
        x1 = int(x - w_/2); y1 = int(y - h_/2); x2 = int(x + w_/2); y2 = int(y + h_/2)
        color = trackers[tid]['color']
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, f"ID:{tid}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # draw recently removed tracks (lost & found visualization) as flashing red boxes
    # now_ts = time.time()
    # new_removed = []
    # for fidx, bbox, ts in removed_buffer:
    #     # show for 2 seconds after removal
    #     if now_ts - ts < 0.5:
    #         x1, y1, x2, y2 = bbox
    #         thickness = 2 if int((now_ts - ts) * 5) % 2 == 0 else 1
    #         cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), thickness)
    #         cv2.putText(vis, "LOST", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    #         new_removed.append((fidx, bbox, ts))
    # removed_buffer = new_removed

    # 7) CSV of active trackers positions already logged when assigned/created

    # 8) FPS calc & overlay
    t1 = time.time()
    instant_fps = 1.0 / (t1 - prev_time) if (t1 - prev_time) > 0 else 0.0
    fps = FPS_SMOOTHING * fps + (1.0 - FPS_SMOOTHING) * instant_fps
    prev_time = t1
    cv2.putText(vis, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
    cv2.putText(vis, f"Tracks: {len(trackers)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    out.write(vis)
    cv2.imshow("Thermal Human Detection + Multi Tracking", vis)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# cleanup
cap.release()
out.release()
cv2.destroyAllWindows()
csv_file.close()
print("[✔] Done. Output saved:", VIDEO_OUT, "CSV:", CSV_OUT)
