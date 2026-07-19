"""
AegisEye — Main Entry Point
Starts detection loops for all configured cameras.

Usage:
    python main.py                      (GUI video selector)
    python main.py test_videos/file.mp4 (direct path override)
"""

import sys
import os
import threading
import tkinter as tk
from tkinter import filedialog
import config
from core.detector import run_detection_loop

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov")


def select_video_gui():
    """Show a tkinter GUI to pick a video file."""
    video_dir = os.path.join(config.BASE_DIR, "test_videos")
    videos = []
    if os.path.isdir(video_dir):
        for f in os.listdir(video_dir):
            if f.lower().endswith(VIDEO_EXTENSIONS):
                full_path = os.path.join(video_dir, f)
                videos.append((f, full_path, os.path.getmtime(full_path), os.path.getsize(full_path)))
        videos.sort(key=lambda v: v[2], reverse=True)

    selected_path = [None]

    root = tk.Tk()
    root.title("AegisEye — Select Video")
    root.resizable(False, False)

    # Dark theme colors
    bg = "#1e1e2e"
    fg = "#cdd6f4"
    accent = "#89b4fa"
    listbg = "#313244"
    listfg = "#cdd6f4"
    selbg = "#45475a"

    root.configure(bg=bg)

    # Center on screen
    w, h = 400, 350
    sx = root.winfo_screenwidth() // 2 - w // 2
    sy = root.winfo_screenheight() // 2 - h // 2
    root.geometry(f"{w}x{h}+{sx}+{sy}")

    # Title label
    title = tk.Label(root, text="Select a video to analyze", font=("Segoe UI", 12, "bold"), bg=bg, fg=fg)
    title.pack(pady=(15, 8))

    # Listbox with scrollbar
    frame = tk.Frame(root, bg=bg)
    frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=(0, 10))

    scrollbar = tk.Scrollbar(frame)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    listbox = tk.Listbox(
        frame, font=("Consolas", 10), bg=listbg, fg=listfg,
        selectbackground=selbg, selectforeground=accent,
        highlightthickness=0, bd=0, activestyle="none",
        yscrollcommand=scrollbar.set,
    )
    listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scrollbar.config(command=listbox.yview)

    for name, _, _, size in videos:
        size_mb = size / (1024 * 1024)
        listbox.insert(tk.END, f"  {name}  ({size_mb:.1f} MB)")

    if videos:
        listbox.select_set(0)

    def on_run():
        idx = listbox.curselection()
        if idx:
            selected_path[0] = videos[idx[0]][1]
            root.destroy()

    def on_double_click(event):
        on_run()

    def on_browse():
        path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video files", "*.mp4 *.avi *.mkv *.mov"), ("All files", "*.*")],
        )
        if path:
            selected_path[0] = path
            root.destroy()

    listbox.bind("<Double-1>", on_double_click)

    # Buttons
    btn_frame = tk.Frame(root, bg=bg)
    btn_frame.pack(pady=(0, 15))

    btn_style = {"font": ("Segoe UI", 10), "bd": 0, "padx": 16, "pady": 6, "cursor": "hand2"}

    browse_btn = tk.Button(btn_frame, text="Browse...", bg="#45475a", fg=fg, activebackground=selbg, activeforeground=fg, command=on_browse, **btn_style)
    browse_btn.pack(side=tk.LEFT, padx=5)

    run_btn = tk.Button(btn_frame, text="Run", bg=accent, fg="#1e1e2e", activebackground="#74c7ec", activeforeground="#1e1e2e", command=on_run, **btn_style)
    run_btn.pack(side=tk.LEFT, padx=5)

    root.mainloop()

    if selected_path[0] is None:
        print("No video selected. Exiting.")
        sys.exit(0)

    return selected_path[0]


def main():
    # Command line override
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
        if not os.path.isabs(video_path):
            video_path = os.path.join(config.BASE_DIR, video_path)
        if not os.path.exists(video_path):
            print(f"ERROR: File not found: {video_path}")
            sys.exit(1)
    else:
        video_path = select_video_gui()

    print("=" * 60)
    print("  AegisEye — Real-Time Accident Detection System")
    print("=" * 60)
    print(f"  Video: {os.path.basename(video_path)}")
    print(f"  Model A: {os.path.basename(config.MODEL_A_PATH)}")
    print(f"  Model B: {os.path.basename(config.MODEL_B_PATH)}")
    print(f"  Frame skip: every {config.FRAME_SKIP}th frame")
    print(f"  Buffer: {config.BUFFER_SECONDS} seconds")
    print("=" * 60)

    camera = config.CAMERAS[0].copy()
    camera["url"] = video_path

    if len(config.CAMERAS) <= 1:
        run_detection_loop(camera)
    else:
        threads = []
        for cam in config.CAMERAS:
            t = threading.Thread(
                target=run_detection_loop,
                args=(cam,),
                daemon=True,
                name=f"thread-{cam['id']}",
            )
            t.start()
            threads.append(t)
            print(f"  Started thread for {cam['id']}")

        for t in threads:
            t.join()


if __name__ == "__main__":
    main()
