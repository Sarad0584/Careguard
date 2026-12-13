"""Desktop GUI Application for Elder Fall Detection System using Tkinter & Pillow."""

import datetime
import os
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw, ImageTk

from src.alerts import AlertManager
from src.config import AppConfig
from src.detector import FallDetector, FallState
from src.pose import get_pose_estimator
from src.utils import VideoStream
from src.visualization import PoseVisualizer


class ElderFallDetectionGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Elder Fall Detection System - AI Monitor")
        self.root.geometry("1180x760")
        self.root.minsize(1000, 680)
        self.root.configure(bg="#1a1a1e")

        # Configuration and Engine State
        self.config = AppConfig.load()
        self.is_running = False
        self.stream_thread = None
        self.video_stream = None
        self.pose_estimator = None
        self.fall_detector = None
        self.alert_manager = None
        
        self.current_frame = None
        self.fps = 0.0
        self.last_frame_time = time.time()
        self.blink_state = False

        # Build UI
        self._setup_styles()
        self._build_header()
        self._build_body()
        self._build_statusbar()

        # Keyboard shortcuts
        self.root.bind("<Key-f>", lambda e: self._on_simulate_fall())
        self.root.bind("<Key-F>", lambda e: self._on_simulate_fall())
        self.root.bind("<Key-u>", lambda e: self._on_simulate_upright())
        self.root.bind("<Key-U>", lambda e: self._on_simulate_upright())
        self.root.bind("<Key-r>", lambda e: self._on_reset_alert())
        self.root.bind("<Key-R>", lambda e: self._on_reset_alert())
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)

        # Show welcome blank canvas
        self._render_placeholder()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TLabel", background="#1a1a1e", foreground="#e0e0e0", font=("Segoe UI", 10))
        style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"), foreground="#00d2ff", background="#121215")
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=6)
        style.configure("TCombobox", padding=4)

    def _build_header(self):
        header_frame = tk.Frame(self.root, bg="#121215", height=60)
        header_frame.pack(fill=tk.X, side=tk.TOP)

        title = tk.Label(
            header_frame,
            text="🚶‍♂️ ELDER FALL DETECTION & MONITORING SYSTEM",
            font=("Segoe UI", 15, "bold"),
            fg="#00d2ff",
            bg="#121215",
            padx=20,
            pady=15,
        )
        title.pack(side=tk.LEFT)

        self.emergency_label = tk.Label(
            header_frame,
            text="",
            font=("Segoe UI", 12, "bold"),
            fg="#ffffff",
            bg="#121215",
            padx=20,
        )
        self.emergency_label.pack(side=tk.RIGHT)

    def _build_body(self):
        body = tk.Frame(self.root, bg="#1a1a1e")
        body.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        # Left Column: Video Feed Canvas
        left_frame = tk.Frame(body, bg="#121215", relief=tk.RIDGE, bd=1)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        self.canvas_w = 760
        self.canvas_h = 560
        self.video_canvas = tk.Canvas(
            left_frame,
            bg="#0f0f12",
            width=self.canvas_w,
            height=self.canvas_h,
            highlightthickness=0,
        )
        self.video_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Right Column: Controls & Metrics Dashboard
        right_frame = tk.Frame(body, bg="#1a1a1e", width=360)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)
        right_frame.pack_propagate(False)

        # 1. Status Card
        status_box = tk.LabelFrame(
            right_frame,
            text=" 📊 System Status ",
            font=("Segoe UI", 11, "bold"),
            fg="#00d2ff",
            bg="#24242b",
            relief=tk.GROOVE,
            padx=12,
            pady=10,
        )
        status_box.pack(fill=tk.X, pady=(0, 10))

        self.status_badge = tk.Label(
            status_box,
            text="● STANDBY",
            font=("Segoe UI", 13, "bold"),
            fg="#888888",
            bg="#24242b",
        )
        self.status_badge.pack(anchor="w", pady=(0, 5))

        self.lbl_angle = tk.Label(
            status_box,
            text="Torso Inclination: --",
            font=("Segoe UI", 10),
            fg="#cccccc",
            bg="#24242b",
        )
        self.lbl_angle.pack(anchor="w")

        self.lbl_aspect = tk.Label(
            status_box,
            text="Aspect Ratio (W/H): --",
            font=("Segoe UI", 10),
            fg="#cccccc",
            bg="#24242b",
        )
        self.lbl_aspect.pack(anchor="w")

        self.lbl_floor_time = tk.Label(
            status_box,
            text="Time on Ground: 0.0s",
            font=("Segoe UI", 10),
            fg="#cccccc",
            bg="#24242b",
        )
        self.lbl_floor_time.pack(anchor="w")

        self.lbl_fps = tk.Label(
            status_box,
            text="Inference FPS: --",
            font=("Segoe UI", 10),
            fg="#888888",
            bg="#24242b",
        )
        self.lbl_fps.pack(anchor="w")

        # 2. Source & Model Selection
        config_box = tk.LabelFrame(
            right_frame,
            text=" ⚙️ Settings & Source ",
            font=("Segoe UI", 11, "bold"),
            fg="#00d2ff",
            bg="#24242b",
            relief=tk.GROOVE,
            padx=12,
            pady=8,
        )
        config_box.pack(fill=tk.X, pady=(0, 10))

        tk.Label(config_box, text="Video Source:", bg="#24242b", fg="#dddddd").pack(anchor="w")
        self.source_var = tk.StringVar(value="Laptop Webcam (Integrated Camera)")
        self.source_combo = ttk.Combobox(
            config_box,
            textvariable=self.source_var,
            values=[
                "Laptop Webcam (Integrated Camera)",
                "External Webcam (Device 1)",
                "Select Video File...",
                "Synthetic Mode (Simulation)",
            ],
            state="readonly",
        )
        self.source_combo.pack(fill=tk.X, pady=(2, 6))
        self.source_combo.bind("<<ComboboxSelected>>", self._on_source_change)

        tk.Label(config_box, text="Pose Backend:", bg="#24242b", fg="#dddddd").pack(anchor="w")
        self.backend_var = tk.StringVar(value="YOLOv8-Pose (Deep Learning)")
        self.backend_combo = ttk.Combobox(
            config_box,
            textvariable=self.backend_var,
            values=["YOLOv8-Pose (Deep Learning)", "Mock (Built-in Demo)", "MediaPipe Pose"],
            state="readonly",
        )
        self.backend_combo.pack(fill=tk.X, pady=(2, 4))

        # 3. Actions & Simulation
        action_box = tk.LabelFrame(
            right_frame,
            text=" 🕹️ Actions & Testing ",
            font=("Segoe UI", 11, "bold"),
            fg="#00d2ff",
            bg="#24242b",
            relief=tk.GROOVE,
            padx=12,
            pady=8,
        )
        action_box.pack(fill=tk.X, pady=(0, 10))

        btn_row1 = tk.Frame(action_box, bg="#24242b")
        btn_row1.pack(fill=tk.X, pady=4)
        self.btn_start = tk.Button(
            btn_row1,
            text="▶ Start Monitor",
            bg="#2e7d32",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            command=self._on_start_monitoring,
            relief=tk.FLAT,
            padx=10,
            pady=4,
        )
        self.btn_start.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_stop = tk.Button(
            btn_row1,
            text="⏹ Stop",
            bg="#c62828",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            command=self._on_stop_monitoring,
            state=tk.DISABLED,
            relief=tk.FLAT,
            padx=10,
            pady=4,
        )
        self.btn_stop.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        btn_row2 = tk.Frame(action_box, bg="#24242b")
        btn_row2.pack(fill=tk.X, pady=4)
        self.btn_fall = tk.Button(
            btn_row2,
            text="⚠️ Simulate Fall [F]",
            bg="#e65100",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._on_simulate_fall,
            relief=tk.FLAT,
            pady=4,
        )
        self.btn_fall.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_upright = tk.Button(
            btn_row2,
            text="🚶 Stand Up [U]",
            bg="#1565c0",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._on_simulate_upright,
            relief=tk.FLAT,
            pady=4,
        )
        self.btn_upright.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        btn_row3 = tk.Frame(action_box, bg="#24242b")
        btn_row3.pack(fill=tk.X, pady=4)
        self.btn_reset = tk.Button(
            btn_row3,
            text="🔄 Reset Alert [R]",
            bg="#424242",
            fg="white",
            font=("Segoe UI", 9),
            command=self._on_reset_alert,
            relief=tk.FLAT,
        )
        self.btn_reset.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_snapshot = tk.Button(
            btn_row3,
            text="📸 Snapshot",
            bg="#424242",
            fg="white",
            font=("Segoe UI", 9),
            command=self._on_manual_snapshot,
            relief=tk.FLAT,
        )
        self.btn_snapshot.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # 4. Event Log Box
        log_box = tk.LabelFrame(
            right_frame,
            text=" 📝 Recent Events ",
            font=("Segoe UI", 11, "bold"),
            fg="#00d2ff",
            bg="#24242b",
            relief=tk.GROOVE,
            padx=8,
            pady=6,
        )
        log_box.pack(fill=tk.BOTH, expand=True)

        self.log_listbox = tk.Listbox(
            log_box,
            bg="#151518",
            fg="#d0d0d0",
            font=("Consolas", 9),
            bd=0,
            highlightthickness=0,
        )
        self.log_listbox.pack(fill=tk.BOTH, expand=True)
        self._add_log("System initialized and ready.")

    def _build_statusbar(self):
        self.statusbar = tk.Label(
            self.root,
            text="Ready. Click 'Start Monitor' or press [F] to simulate a fall.",
            bg="#121215",
            fg="#999999",
            font=("Segoe UI", 9),
            anchor="w",
            padx=15,
            pady=4,
        )
        self.statusbar.pack(side=tk.BOTTOM, fill=tk.X)

    def _add_log(self, msg: str):
        t_str = datetime.datetime.now().strftime("%H:%M:%S")
        self.log_listbox.insert(tk.END, f"[{t_str}] {msg}")
        self.log_listbox.see(tk.END)

    def _render_placeholder(self):
        w = max(400, self.video_canvas.winfo_width())
        h = max(300, self.video_canvas.winfo_height())
        img = Image.new("RGB", (w, h), color=(18, 18, 22))
        draw = ImageDraw.Draw(img)
        draw.text((w // 2 - 140, h // 2 - 20), "Press 'Start Monitor' to begin feed", fill=(100, 100, 110))
        self.tk_img = ImageTk.PhotoImage(img)
        self.video_canvas.delete("all")
        self.video_canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_img)

    def _on_source_change(self, event=None):
        val = self.source_var.get()
        if "Video File" in val:
            path = filedialog.askopenfilename(
                title="Select Video File",
                filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
            )
            if path:
                self.custom_video_path = path
                self.source_var.set(f"File: {Path(path).name}")
                self._add_log(f"Selected video: {Path(path).name}")
            else:
                self.source_var.set("Synthetic Mode (Simulation)")

    def _on_start_monitoring(self):
        if self.is_running:
            return

        # Determine backend
        backend_choice = self.backend_var.get()
        if "YOLO" in backend_choice:
            backend_code = "yolo"
        elif "MediaPipe" in backend_choice:
            backend_code = "mediapipe"
        else:
            backend_code = "mock"

        # Determine source
        src_val = self.source_var.get()
        if "Laptop Webcam" in src_val or "Device 0" in src_val:
            src_type = "webcam"
            webcam_id = 0
            video_path = ""
        elif "Device 1" in src_val:
            src_type = "webcam"
            webcam_id = 1
            video_path = ""
        elif "File:" in src_val and hasattr(self, "custom_video_path"):
            src_type = "video"
            webcam_id = 0
            video_path = self.custom_video_path
        else:
            src_type = "synthetic"
            webcam_id = 0
            video_path = ""
            backend_code = "mock"

        try:
            self.pose_estimator = get_pose_estimator(
                backend=backend_code,
                weights=self.config.model.yolo_weights,
                confidence_threshold=self.config.model.confidence_threshold,
                device=self.config.model.device,
            )
        except Exception as e:
            messagebox.showwarning(
                "Backend Fallback",
                f"Selected backend ({backend_code}) failed to initialize:\n{e}\n\nFalling back to Synthetic Mock Mode.",
            )
            self.pose_estimator = get_pose_estimator("mock")
            src_type = "synthetic"
            self.backend_var.set("Mock (Built-in Demo)")

        self.fall_detector = FallDetector(self.config.detector)
        self.alert_manager = AlertManager(self.config.alerts)
        self.visualizer = PoseVisualizer(self.config.visualization)
        self.video_stream = VideoStream(
            source=src_type,
            webcam_id=webcam_id,
            video_path=video_path,
            width=self.config.source.width,
            height=self.config.source.height,
        )

        self.is_running = True
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.status_badge.config(text="● MONITORING", fg="#00e676")
        self._add_log(f"Started monitoring (Source: {src_type}, Backend: {backend_code})")

        self.stream_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.stream_thread.start()

    def _on_stop_monitoring(self):
        self.is_running = False
        if self.video_stream:
            self.video_stream.release()
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.status_badge.config(text="● STOPPED", fg="#888888")
        self.emergency_label.config(text="", bg="#121215")
        self._add_log("Monitoring stopped.")
        self._render_placeholder()

    def _on_simulate_fall(self):
        if self.pose_estimator and hasattr(self.pose_estimator, "set_mode"):
            self.pose_estimator.set_mode("fallen")
            self._add_log("Triggered: Simulated FALL [F]")
        else:
            self._add_log("Simulated fall only available in Mock/Synthetic mode.")

    def _on_simulate_upright(self):
        if self.pose_estimator and hasattr(self.pose_estimator, "set_mode"):
            self.pose_estimator.set_mode("standing")
            self._add_log("Triggered: Simulated STAND UP [U]")
        else:
            self._add_log("Simulated upright only available in Mock/Synthetic mode.")

    def _on_reset_alert(self):
        if self.fall_detector:
            self.fall_detector.trackers.clear()
        self.emergency_label.config(text="", bg="#121215")
        self._add_log("Alert manually reset.")

    def _on_manual_snapshot(self):
        if self.current_frame is not None and self.alert_manager:
            path = self.alert_manager.snapshot_mgr.save_snapshot(
                self.current_frame, {"type": "manual_snapshot"}
            )
            self._add_log(f"Manual snapshot saved.")

    def _stream_loop(self):
        prev_time = time.time()
        fps = 0.0

        while self.is_running:
            ret, frame = self.video_stream.read()
            if not ret or frame is None:
                if self.video_stream.source_type == "synthetic":
                    time.sleep(0.033)
                else:
                    self.root.after(0, self._on_stop_monitoring)
                    break

            now = time.time()
            dt = now - prev_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            prev_time = now

            # Pose estimation
            poses = self.pose_estimator.process_frame(frame)

            # Fall detection
            frame_h = frame.shape[0] if hasattr(frame, "shape") else 720
            outputs = self.fall_detector.process(poses, timestamp=now, frame_height=frame_h)

            for out in outputs:
                if out.is_fall_alert:
                    self.alert_manager.trigger_fall_alert(out, frame=frame)
                    self.root.after(0, lambda m=out.message: self._add_log(f"ALERT: {m}"))

            # Render visual frame with pose skeleton and HUD for Tkinter canvas
            annotated_frame = self.visualizer.render(frame, poses, outputs, fps)
            pil_img = self._create_display_image(annotated_frame, poses, outputs, fps)
            self.current_frame = annotated_frame

            # Push to GUI thread
            self.root.after(0, self._update_gui, pil_img, outputs, fps)
            time.sleep(0.015)

    def _create_display_image(self, frame, poses, outputs, fps):
        cw = max(400, self.video_canvas.winfo_width())
        ch = max(300, self.video_canvas.winfo_height())

        # If OpenCV frame exists
        if frame is not None and hasattr(frame, "__array_interface__"):
            import numpy as np
            rgb = frame[:, :, ::-1] if frame.ndim == 3 else frame
            img = Image.fromarray(rgb).resize((cw, ch))
        else:
            # Synthetic frame rendering
            img = Image.new("RGB", (cw, ch), color=(25, 25, 30))
            draw = ImageDraw.Draw(img)
            # Room floor
            draw.line([(0, int(ch * 0.75)), (cw, int(ch * 0.75))], fill=(50, 50, 60), width=2)
            
            # Draw stick figure based on detected pose
            if poses:
                pose = poses[0]
                out = outputs[0] if outputs else None
                state = out.state if out else FallState.NORMAL
                color = (50, 205, 50) if state == FallState.NORMAL else ((255, 60, 60) if state == FallState.FALL_CONFIRMED else (255, 180, 0))

                # Draw scaled bbox
                bx1, by1, bx2, by2 = pose.bbox
                scale_x = cw / 1280.0
                scale_y = ch / 720.0
                draw.rectangle(
                    [bx1 * scale_x, by1 * scale_y, bx2 * scale_x, by2 * scale_y],
                    outline=color,
                    width=3,
                )

                # Draw joints
                for kpt in pose.keypoints.values():
                    kx = kpt.x * scale_x
                    ky = kpt.y * scale_y
                    draw.ellipse([kx - 5, ky - 5, kx + 5, ky + 5], fill=(255, 220, 0))

        return img

    def _update_gui(self, pil_img, outputs, fps):
        if not self.is_running:
            return

        self.tk_img = ImageTk.PhotoImage(pil_img)
        self.video_canvas.delete("all")
        self.video_canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_img)

        # Update telemetry
        self.lbl_fps.config(text=f"Inference FPS: {fps:.1f}")

        if outputs:
            out = outputs[0]
            angle_text = f"{out.torso_angle:.1f}°" if out.torso_angle is not None else "--"
            self.lbl_angle.config(text=f"Torso Inclination: {angle_text}")
            self.lbl_aspect.config(text=f"Aspect Ratio (W/H): {out.aspect_ratio:.2f}")
            self.lbl_floor_time.config(text=f"Time on Ground: {out.time_on_ground:.1f}s")

            if out.state == FallState.FALL_CONFIRMED:
                self.blink_state = not self.blink_state
                bg_col = "#d32f2f" if self.blink_state else "#b71c1c"
                self.status_badge.config(text="● EMERGENCY: FALL CONFIRMED", fg="#ff5252")
                self.emergency_label.config(
                    text="🚨 EMERGENCY: FALL DETECTED - CAREGIVER NOTIFIED",
                    bg=bg_col,
                )
            elif out.state in (FallState.FALLEN_PENDING, FallState.DESCENDING):
                self.status_badge.config(
                    text=f"● VERIFYING FALL ({out.confirmation_progress*100:.0f}%)",
                    fg="#ffb300",
                )
                self.emergency_label.config(text="", bg="#121215")
            else:
                self.status_badge.config(text="● NORMAL", fg="#00e676")
                self.emergency_label.config(text="", bg="#121215")

    def _on_closing(self):
        self._on_stop_monitoring()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = ElderFallDetectionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
