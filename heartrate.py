import cv2
import numpy as np
import mediapipe as mp
from picamera2 import Picamera2
from scipy.signal import butter, filtfilt, welch
import time
import os

# --- INITIALIZE ---
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (1280, 720), "format": "RGB888"})
picam2.configure(config)
picam2.start()

if not os.path.exists('captures'):
    os.makedirs('captures')

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

# --- BUFFERS & LOGIC ---
BUFFER_SIZE = 250
r_buf, g_buf, b_buf, y_motion_buf = [], [], [], []
bpm_history, rr_history = [], []
prev_time = time.time()

# Flag to ensure we only take ONE snap per 100% event
has_snapped_this_cycle = False

def butter_bandpass(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return filtfilt(b, a, data)

def apply_pos_algorithm(R, G, B):
    Rn = R / (np.mean(R) + 1e-6); Gn = G / (np.mean(G) + 1e-6); Bn = B / (np.mean(B) + 1e-6)
    S1 = 3*Rn - 2*Gn
    S2 = 1.5*Rn + Gn - 1.5*Bn
    alpha = np.std(S1) / (np.std(S2) + 1e-6)
    return S1 - alpha * S2

def draw_ring_gauge(img, center, radius, bpm):
    cv2.circle(img, center, radius, (40, 40, 40), 12)
    val = max(min(bpm, 160), 40)
    angle = int((val - 40) / 120 * 270)
    if val < 80: color = (255, 255, 0)      
    elif val < 110: color = (0, 255, 0)     
    elif val < 140: color = (0, 255, 255)   
    else: color = (0, 0, 255)               
    cv2.ellipse(img, center, (radius, radius), 135, 0, angle, color, 12, cv2.LINE_AA)
    cv2.putText(img, f"{bpm}", (center[0]-35, center[1]+10), 2, 1.2, (255, 255, 255), 2)
    cv2.putText(img, "bpm", (center[0]+40, center[1]+10), 2, 0.5, (200, 200, 200), 1)

try:
    while True:
        curr_time = time.time()
        fs = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 30.0
        prev_time = curr_time
        if fs < 15 or fs > 60: fs = 30.0

        raw_frame = picam2.capture_array()
        frame_rgb = raw_frame[:, :, :3].astype(np.uint8)
        results = face_mesh.process(frame_rgb)
        display_frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        h, w, _ = display_frame.shape

        if results.multi_face_landmarks:
            mesh = results.multi_face_landmarks[0]
            fx, fy = int(mesh.landmark[10].x * w), int(mesh.landmark[10].y * h)
            cv2.circle(display_frame, (fx, fy), 4, (0, 255, 0), -1)
            
            roi = display_frame[max(0, fy-20):min(h, fy+20), max(0, fx-20):min(w, fx+20)]
            y_motion_buf.append(mesh.landmark[1].y * h)

            if roi.size > 0:
                r_buf.append(np.mean(roi[:,:,2]))
                g_buf.append(np.mean(roi[:,:,1]))
                b_buf.append(np.mean(roi[:,:,0]))

                if len(r_buf) > BUFFER_SIZE:
                    r_buf.pop(0); g_buf.pop(0); b_buf.pop(0); y_motion_buf.pop(0)
                    
                    # --- DSP ---
                    sig_hr = apply_pos_algorithm(np.array(r_buf), np.array(g_buf), np.array(b_buf))
                    filt_hr = butter_bandpass(sig_hr, 0.75, 3.0, fs)
                    freqs_hr, psd_hr = welch(filt_hr, fs, nperseg=len(filt_hr))
                    
                    bpm = freqs_hr[np.argmax(psd_hr)] * 60
                    conf = min(100, int((np.max(psd_hr) / np.sum(psd_hr)) * 600))
                    
                    sig_rr = np.array(y_motion_buf) - np.mean(y_motion_buf)
                    filt_rr = butter_bandpass(sig_rr, 0.12, 0.45, fs)
                    freqs_rr, psd_rr = welch(filt_rr, fs, nperseg=len(filt_rr))
                    rpm = freqs_rr[np.argmax(psd_rr)] * 60

                    if 45 < bpm < 180: bpm_history.append(bpm)
                    if 8 < rpm < 35: rr_history.append(rpm)
                    if len(bpm_history) > 20: bpm_history.pop(0)
                    if len(rr_history) > 20: rr_history.pop(0)

                    final_hb = int(np.median(bpm_history)) if bpm_history else 0
                    final_rr = int(np.median(rr_history)) if rr_history else 0

                    # --- UI RENDER (MUST DRAW BEFORE SNAP) ---
                    overlay = display_frame.copy()
                    cv2.rectangle(overlay, (10, 10), (350, 160), (0,0,0), -1)
                    cv2.addWeighted(overlay, 0.5, display_frame, 0.5, 0, display_frame)
                    
                    cv2.putText(display_frame, f"Heart Rate: {final_hb}", (25, 50), 2, 0.8, (255, 255, 255), 2)
                    cv2.putText(display_frame, f"Resp Rate: {final_rr}", (25, 90), 2, 0.8, (255, 255, 255), 2)
                    cv2.putText(display_frame, f"Accuracy: {conf}%", (25, 130), 2, 0.6, (200, 200, 200), 1)
                    
                    acc_color = (0, 255, 0) if conf == 100 else (0, 255, 255)
                    cv2.rectangle(display_frame, (25, 140), (25 + int(conf*3), 148), acc_color, -1)
                    
                    draw_ring_gauge(display_frame, (w-150, 150), 90, final_hb)

                    # --- TRIGGER SNAPSHOT LOGIC ---
                    if conf == 100:
                        if not has_snapped_this_cycle:
                            filename = f"captures/Perfect_Lock_{int(time.time())}.jpg"
                            cv2.imwrite(filename, display_frame)
                            print(f"Captured Perfect Data: {filename}")
                            has_snapped_this_cycle = True
                        cv2.putText(display_frame, "DATA RECORDED", (230, 130), 2, 0.4, (0, 255, 0), 1)
                    else:
                        # Reset flag when accuracy drops below 100
                        has_snapped_this_cycle = False

        else:
            cv2.putText(display_frame, "FINDING FACE...", (int(w/2)-100, int(h/2)), 2, 0.8, (0, 255, 255), 2)

        cv2.imshow('HB3 - Smart Watch HUD', display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

finally:
    picam2.stop()
    cv2.destroyAllWindows()
