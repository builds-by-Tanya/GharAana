from flask import Flask, render_template, jsonify, Response, request, redirect, url_for
from flask_cors import CORS
import threading, cv2, time
from datetime import datetime, timedelta
import mediapipe as mp
import os

app = Flask(__name__)
CORS(app)

monitor_active = False
door_log, fall_log = [], []
lock = threading.Lock()
latest_frame = None
alert_state = {"fall": False, "timestamp": None}
routine_alert_state = {"deviation": False, "message": "", "timestamp": None}
testing_mode = False
routine_averages = {}
last_routine_update = None

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

TIME_BLOCKS = [(0, 5), (5, 10), (10, 15), (15, 20)]
BLOCK_NAMES = ["Morning (5-10 AM)", "Late Morning (10 AM-3 PM)", "Evening (3-8 PM)", "Night (8 PM-1 AM)"]

def get_time_multiplier():
    return 1440 if testing_mode else 1

def get_adjusted_now():
    if testing_mode:
        start_time = getattr(get_adjusted_now, 'start_time', None)
        if start_time is None:
            start_time = datetime.now()
            get_adjusted_now.start_time = start_time
        elapsed_real = (datetime.now() - start_time).total_seconds()
        elapsed_simulated = elapsed_real * get_time_multiplier()
        return start_time + timedelta(seconds=elapsed_simulated)
    return datetime.now()

def load_door_logs_from_file():
    if os.path.exists("door_log.txt"):
        logs = []
        with open("door_log.txt", "r") as f:
            for line in f:
                if "Door movement detected at" in line:
                    ts_str = line.split("at ")[1].strip()
                    logs.append({"timestamp": ts_str, "event": "Door movement detected"})
        return logs
    return []

def parse_timestamp(ts_str):
    try:
        return datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
    except:
        return None

def get_hour_in_cycle(dt):
    hour = dt.hour
    minute = dt.minute
    if hour >= 5:
        return hour - 5 + (minute / 60.0)
    else:
        return hour + 19 + (minute / 60.0)

def get_time_block(hour_in_cycle):
    for i, (start, end) in enumerate(TIME_BLOCKS):
        if start <= hour_in_cycle < end:
            return i
    return None

def hour_to_clock_time(hour_in_cycle):
    real_hour = (5 + hour_in_cycle) % 24
    hour = int(real_hour)
    minute = int((real_hour % 1) * 60)
    return f"{hour:02d}:{minute:02d}"

def analyze_routine():
    all_logs = load_door_logs_from_file()
    with lock:
        all_logs.extend(door_log)
    if len(all_logs) < 3:
        return None
    now = get_adjusted_now()
    seven_days_ago = now - timedelta(days=7)
    block_times = {i: [] for i in range(4)}
    for log in all_logs:
        dt = parse_timestamp(log["timestamp"])
        if dt and dt >= seven_days_ago:
            hour_in_cycle = get_hour_in_cycle(dt)
            block = get_time_block(hour_in_cycle)
            if block is not None:
                block_times[block].append(hour_in_cycle)
    block_averages = {}
    for block, times in block_times.items():
        if times:
            block_averages[block] = sum(times) / len(times)
    return block_averages

def should_update_routine():
    global last_routine_update
    now = get_adjusted_now()
    if last_routine_update is None:
        return True
    if testing_mode:
        time_diff_sim = (now - last_routine_update).total_seconds()
        return time_diff_sim >= 60*1440
    else:
        if now.hour >= 5 and last_routine_update.hour < 5:
            return True
        if now.date() > last_routine_update.date() and now.hour >= 5:
            return True
        return False

def update_routine_averages():
    global routine_averages, last_routine_update
    new_averages = analyze_routine()
    if new_averages:
        with lock:
            routine_averages = new_averages
            last_routine_update = get_adjusted_now()
        print(f"[Routine] Updated averages at {last_routine_update.strftime('%Y-%m-%d %H:%M:%S')}")
        for block, avg in routine_averages.items():
            print(f"  {BLOCK_NAMES[block]}: {hour_to_clock_time(avg)}")

def check_routine_deviation():
    global routine_alert_state
    if should_update_routine():
        update_routine_averages()
    if not routine_averages:
        return
    now = get_adjusted_now()
    current_hour = get_hour_in_cycle(now)
    current_block = get_time_block(current_hour)
    if current_block is None:
        return
    if current_block not in routine_averages:
        return
    avg_exit_time = routine_averages[current_block]
    time_diff = current_hour - avg_exit_time
    if time_diff > 2.0:
        with lock:
            all_logs = door_log.copy()
        all_logs.extend(load_door_logs_from_file())
        today_start = now.replace(hour=5 if now.hour >= 5 else 5, minute=0, second=0, microsecond=0)
        if now.hour < 5:
            today_start -= timedelta(days=1)
        block_start_hour = TIME_BLOCKS[current_block][0]
        if block_start_hour >= 24:
            block_start_hour -= 24
        block_logs = []
        for log in all_logs:
            dt = parse_timestamp(log["timestamp"])
            if dt and dt >= today_start:
                log_block = get_time_block(get_hour_in_cycle(dt))
                if log_block == current_block:
                    block_logs.append(dt)
        if not block_logs:
            expected_time = hour_to_clock_time(avg_exit_time)
            with lock:
                routine_alert_state["deviation"] = True
                routine_alert_state["message"] = f"No door activity in {BLOCK_NAMES[current_block]} - Expected around {expected_time}, now {time_diff:.1f} hours late"
                routine_alert_state["timestamp"] = now.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[ALERT] Routine deviation detected: {routine_alert_state['message']}")
        else:
            with lock:
                if routine_alert_state["deviation"]:
                    print(f"[ALERT] Routine deviation cleared at {now.strftime('%Y-%m-%d %H:%M:%S')}")
                routine_alert_state["deviation"] = False
    else:
        with lock:
            if routine_alert_state["deviation"]:
                print(f"[ALERT] Routine deviation cleared at {now.strftime('%Y-%m-%d %H:%M:%S')}")
            routine_alert_state["deviation"] = False

def routine_monitor_thread():
    print("[Routine] Monitoring thread started")
    while True:
        try:
            check_routine_deviation()
        except Exception as e:
            print(f"[Routine] Check error: {e}")
            import traceback
            traceback.print_exc()
        sleep_time = 5 if testing_mode else 60
        time.sleep(sleep_time)

def run_combined_monitor():
    global monitor_active, latest_frame, alert_state
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Camera not found.")
        monitor_active = False
        return
    print("[System] Monitoring started.")
    door_x, door_y, door_w, door_h = 200, 100, 200, 300
    ret, frame1 = cap.read()
    if not ret:
        print("Error: Cannot read camera.")
        monitor_active = False
        return
    prev_gray = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)
    while monitor_active:
        ret, frame = cap.read()
        if not ret:
            continue
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_gray = cv2.GaussianBlur(frame_gray, (21, 21), 0)
        roi_prev = prev_gray[door_y:door_y+door_h, door_x:door_x+door_w]
        roi_curr = frame_gray[door_y:door_y+door_h, door_x:door_x+door_w]
        diff = cv2.absdiff(roi_prev, roi_curr)
        thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        door_moved = any(cv2.contourArea(c) > 1000 for c in contours)
        frame_display = frame.copy()
        if door_moved:
            ts = get_adjusted_now().strftime("%Y-%m-%d %H:%M:%S")
            with lock:
                door_log.append({"timestamp": ts, "event": "Door movement detected"})
            with open("door_log.txt", "a") as f:
                f.write(f"Door movement detected at {ts}\n")
            print(f"[Door] Movement detected at {ts}")
            cv2.rectangle(frame_display, (door_x, door_y), (door_x+door_w, door_y+door_h), (0, 255, 0), 2)
            cv2.putText(frame_display, "DOOR MOVEMENT", (door_x, door_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.rectangle(frame_display, (door_x, door_y), (door_x+door_w, door_y+door_h), (255, 255, 255), 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame_display, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            lmk = results.pose_landmarks.landmark
            diff_y = abs(lmk[mp_pose.PoseLandmark.LEFT_HIP.value].y - lmk[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y)
            if diff_y < 0.1:
                ts = get_adjusted_now().strftime("%Y-%m-%d %H:%M:%S")
                with lock:
                    fall_log.append({"timestamp": ts, "event": "Fall detected"})
                    alert_state["fall"] = True
                    alert_state["timestamp"] = ts
                with open("fall_log.txt", "a") as f:
                    f.write(f"Fall detected at {ts}\n")
                cv2.putText(frame_display, "⚠ FALL DETECTED!", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            else:
                cv2.putText(frame_display, "Monitoring posture...", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(frame_display, "No person detected", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        with lock:
            latest_frame = frame_display.copy()
        prev_gray = frame_gray
        time.sleep(0.05)
    cap.release()
    print("[System] Monitoring stopped.")

@app.route("/", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if username == "admin" and password == "admin123":
            return redirect(url_for("dashboard"))
        else:
            error = "Invalid username or password"
    return render_template("login.html", error=error)

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/api/start_monitor", methods=["POST"])
def start_monitor():
    global monitor_active
    if not monitor_active:
        monitor_active = True
        threading.Thread(target=run_combined_monitor, daemon=True).start()
    return jsonify({"message": "Monitoring started"})

@app.route("/api/stop_monitor", methods=["POST"])
def stop_monitor():
    global monitor_active
    monitor_active = False
    return jsonify({"message": "Monitoring stopped"})

@app.route("/api/alert")
def get_alert():
    with lock:
        return jsonify(alert_state)

@app.route("/api/routine_alert")
def get_routine_alert():
    with lock:
        return jsonify(routine_alert_state)

@app.route("/api/routine_stats")
def get_routine_stats():
    with lock:
        current_averages = routine_averages.copy()
    if not current_averages:
        return jsonify({"available": False, "message": "Collecting door activity data...", "last_updated": "Never"})
    stats = []
    for block in range(4):
        if block in current_averages:
            avg_hour = current_averages[block]
            stats.append({"block": BLOCK_NAMES[block], "average_time": hour_to_clock_time(avg_hour), "has_data": True})
    all_logs = load_door_logs_from_file()
    with lock:
        all_logs.extend(door_log)
    days_set = set()
    for log in all_logs:
        dt = parse_timestamp(log["timestamp"])
        if dt:
            days_set.add(dt.date())
    now = get_adjusted_now()
    return jsonify({
        "available": True,
        "stats": stats,
        "last_updated": last_routine_update.strftime("%Y-%m-%d %H:%M:%S") if last_routine_update else "Never",
        "current_time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "days_collected": len(days_set)
    })

@app.route("/api/toggle_testing", methods=["POST"])
def toggle_testing():
    global testing_mode
    testing_mode = not testing_mode
    if testing_mode:
        get_adjusted_now.start_time = datetime.now()
        print("[Testing] Mode ENABLED - 1 minute = 1 day")
    else:
        print("[Testing] Mode DISABLED")
    return jsonify({"testing_mode": testing_mode})

@app.route("/api/testing_status")
def testing_status():
    now = get_adjusted_now()
    return jsonify({"testing_mode": testing_mode, "current_time": now.strftime("%Y-%m-%d %H:%M:%S"), "has_routine_data": len(routine_averages) > 0})

@app.route("/api/logs/door")
def get_door_logs():
    with lock:
        return jsonify(door_log[-100:])

@app.route("/api/logs/fall")
def get_fall_logs():
    with lock:
        return jsonify(fall_log[-100:])

@app.route("/video_feed")
def video_feed():
    def generate():
        global latest_frame
        while True:
            with lock:
                if latest_frame is not None:
                    ret, buffer = cv2.imencode(".jpg", latest_frame)
                    if not ret:
                        continue
                    frame = buffer.tobytes()
                else:
                    continue
            yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.05)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    print("=" * 60)
    print("Starting Ghar Aana - Unified Monitoring System")
    print("=" * 60)
    for log_file in ["door_log.txt", "fall_log.txt"]:
        if os.path.exists(log_file):
            os.remove(log_file)
            print(f"  - Cleared {log_file}")
    threading.Thread(target=routine_monitor_thread, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, debug=True)
