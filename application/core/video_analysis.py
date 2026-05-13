import cv2
import torch
import numpy as np
import mediapipe as mp
import json
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime


# ---------------- VIDEO ----------------
class VideoProcessing:
    def __init__(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps <= 0:
            self.fps = 30

    def frames(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            yield frame, rgb, frame.shape[:2]  

    def release(self):
        self.cap.release()


class HandLandmarker:
    def __init__(self, num_hands, min_hand_detection_confidence, min_hand_presence_confidence, min_tracking_confidence):
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        model_path = "assets/hand_landmarker.task"  # 🔥 hardcoded

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(Path(model_path).resolve())),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.landmarker = HandLandmarker.create_from_options(options)

    def process_frame(self, rgb_frame, timestamp):
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )
        return self.landmarker.detect_for_video(mp_image, int(timestamp))

    def close(self):
        self.landmarker.close()


class YOLO_detection:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def process_frame(self, frame):
        return self.model(frame, device=self.device)[0]



FINGERTIPS = [4, 8, 12, 16, 20]


def get_fingertips(hand_frame, w, h):
    points = []
    if not hand_frame.hand_landmarks:
        return points

    for hand_idx, hand in enumerate(hand_frame.hand_landmarks):
        for idx in FINGERTIPS:
            lm = hand[idx]
            px = int(lm.x * w)
            py = int(lm.y * h)

            points.append((hand_idx, idx, px, py))  

    return points

def get_polygons(yolo_frame):
    if not hasattr(yolo_frame, "obb") or yolo_frame.obb is None:
        return []

    polygons = []
    for i, obb in enumerate(yolo_frame.obb.xyxyxyxy):
        poly = obb.cpu().numpy().reshape(4, 2)

        # 🔥 confidence score
        conf = float(yolo_frame.obb.conf[i].cpu().item())

        polygons.append((poly, conf))

    return polygons

def map_fingertip_to_bb(px, py, polygon):
    if cv2.pointPolygonTest(polygon, (px, py), False) < 0:
        return None

    p0, p1, p3 = polygon[0], polygon[1], polygon[3]

    x_axis = p1 - p0
    y_axis = p3 - p0

    x_len = np.linalg.norm(x_axis)
    y_len = np.linalg.norm(y_axis)

    if x_len == 0 or y_len == 0:
        return None

    x_unit = x_axis / x_len
    y_unit = y_axis / y_len

    vec = np.array([px, py]) - p0

    x_local = np.dot(vec, x_unit)
    y_local = np.dot(vec, y_unit)

    return {
        "x_norm": float(x_local / x_len),
        "y_norm": float(y_local / y_len),
    }

def select_best_polygon(polygons):
    if not polygons:
        return None

    # pick highest confidence polygon
    best_polygon, best_conf = max(polygons, key=lambda x: x[1])
    return best_polygon, best_conf


def process_video(video_path, hand_model, yolo_model):

    vp = VideoProcessing(video_path)

    output = []

    timestamp = 0
    frame_idx = 0

    for frame, rgb, (h, w) in vp.frames():

        hand_result = hand_model.process_frame(rgb, timestamp)
        yolo_result = yolo_model.process_frame(frame)

        frame_data = {
            "frame": frame_idx,
            "timestamp_ms": int(timestamp),
            "interactions": []
        }

        fingertips = get_fingertips(hand_result, w, h)
        polygons = get_polygons(yolo_result)

        # ---- select ONE polygon for the frame ----
        best = select_best_polygon(polygons)

        if best is not None:
            best_polygon, best_conf = best

            missed = 0

            for hand_id, finger_id, px, py in fingertips:

                mapped = map_fingertip_to_bb(px, py, best_polygon)

                if mapped is None:
                    missed += 1
                    continue

                frame_data["interactions"].append({
                    "hand": int(hand_id),
                    "finger": int(finger_id),
                    "abs": [int(px), int(py)],
                    "norm": [mapped["x_norm"], mapped["y_norm"]],
                    "confidence": best_conf,
                    "polygon": best_polygon.tolist(),
                })

            frame_data["total_fingertips"] = len(fingertips)
            frame_data["valid_interactions"] = len(frame_data["interactions"])

            if missed > 0:
                frame_data["missed"] = missed

            if not frame_data["interactions"]:
                frame_data["status"] = "no_valid_interactions"

        output.append(frame_data)

        timestamp += 1000 / vp.fps
        frame_idx += 1

    vp.release()

    return output


import json
import numpy as np
from pathlib import Path
from scipy.signal import savgol_filter
from datetime import datetime


MIN_TRACK_LENGTH = 5
WINDOW = 7
POLY = 2


def interpolate_track(frames, values):
    full_frames = list(range(frames[0], frames[-1] + 1))
    full_values = np.interp(full_frames, frames, values)
    return full_frames, full_values


def smooth(values):
    if len(values) < WINDOW:
        return values
    return savgol_filter(values, WINDOW, POLY)

def smooth_region_events(events, window=3):
    if len(events) < window:
        return events

    regions = [e["region"] for e in events]

    smoothed = []
    for i in range(len(regions)):
        start = max(0, i - window//2)
        end = min(len(regions), i + window//2 + 1)
        chunk = regions[start:end]

        majority = max(set(chunk), key=chunk.count)

        smoothed.append({
            "region": majority,
            "frame": events[i]["frame"]
        })

    # remove duplicates
    final = []
    for e in smoothed:
        if not final or final[-1]["region"] != e["region"]:
            final.append(e)

    return final

def process_and_save_per_finger(input_json_path, out_dir, region_json_path):
    with open(input_json_path, "r") as f:
        data = json.load(f)

    tracks = {}

    # -------- group by finger --------
    for frame in data:
        frame_id = frame["frame"]

        for inter in frame["interactions"]:
            hand = inter["hand"]
            finger = inter["finger"]
            x, y = inter["norm"]

            key = (hand, finger)

            if key not in tracks:
                tracks[key] = {"frames": [], "x": [], "y": []}

            tracks[key]["frames"].append(frame_id)
            tracks[key]["x"].append(x)
            tracks[key]["y"].append(y)

    regions = load_regions(region_json_path)
    validate_regions(regions)
    # -------- process each finger --------
    for (hand, finger), track in tracks.items():
        frames = track["frames"]
        x = track["x"]
        y = track["y"]

        idx = np.argsort(frames)
        frames = np.array(frames)[idx]
        x = np.array(x)[idx]
        y = np.array(y)[idx]

        if len(frames) < MIN_TRACK_LENGTH:
            continue

        frames_full, x_full = interpolate_track(frames, x)
        _, y_full = interpolate_track(frames, y)

        x_s = smooth(x_full)
        y_s = smooth(y_full)

        finger_data = []
        for i, f_id in enumerate(frames_full):
            finger_data.append({
                "frame": int(f_id),
                "norm": [float(x_s[i]), float(y_s[i])]
            })

        
        region_sequence = extract_region_sequence_with_time(finger_data, regions)
        region_sequence = smooth_region_events(region_sequence)

        # -------- save inside SAME folder --------
        finger_dir = out_dir / f"hand_{hand}" / f"finger_{finger}"
        finger_dir.mkdir(parents=True, exist_ok=True)

        out_file = finger_dir / "cleaned.json"

        with open(out_file, "w") as f:
            json.dump(finger_data, f, indent=4)

        out_seq_file = finger_dir / "transitions.json"

        with open(out_seq_file, "w") as f:
            json.dump({
                "hand": hand,
                "finger": finger,
                "sequence": region_sequence
            }, f, indent=4)

        print(f"Saved finger {finger} → {out_file}")

def validate_regions(regions):
    for name, (x1, y1, x2, y2) in regions.items():
        if not (0 <= x1 <= 1 and 0 <= x2 <= 1 and 0 <= y1 <= 1 and 0 <= y2 <= 1):
            raise ValueError(
                f"Region '{name}' must be normalized (0–1). Got: {regions[name]}"
            )

def load_regions(region_json_path):
    with open(region_json_path, "r") as f:
        return json.load(f)

def get_region_label(x, y, regions):
    for label, (x1, y1, x2, y2) in regions.items():
        if x1 <= x <= x2 and y1 <= y <= y2:
            return label
    return None

def extract_region_sequence_with_time(finger_data, regions):
    sequence = []
    prev_region = None

    for point in finger_data:
        x, y = point["norm"]
        frame = point["frame"]

        region = get_region_label(x, y, regions)

        if region is None:
            continue

        if region != prev_region:
            sequence.append({
                "region": region,
                "frame": frame
            })
            prev_region = region

    return sequence

def run_batch_video_analysis(video_folder, model_path, region_json_path, num_hands = 2, min_hand_detection_confidence = 0.5, min_hand_presence_confidence = 0.5, min_tracking_confidence = 0.5):

    hand_model = HandLandmarker(num_hands, min_hand_detection_confidence, min_hand_presence_confidence, min_tracking_confidence)
    yolo_model = YOLO_detection(model_path)

    video_extensions = {".mp4", ".avi", ".mov", ".mkv"}

    for video_file in Path(video_folder).iterdir():
        if video_file.suffix.lower() not in video_extensions:
            continue

        print(f"Processing: {video_file}")

       
        output = process_video(str(video_file), hand_model, yolo_model)

        # -------- SAVE --------
        now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base_dir = Path(__file__).resolve().parent
        out_dir = base_dir / "../../output" / f"{video_file.stem}_{now}"
        out_dir = out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        out_file = out_dir / "mapped_finger_coordinates_combined.json"

        with open(out_file, "w") as f:
            json.dump(output, f, indent=4)

        print(f"Saved: {out_file}")

        process_and_save_per_finger(out_file, out_dir, region_json_path)

    hand_model.close()