"""
Emotion Detection Application
A modern UI/UX for detecting emotions from Face, Voice, and Text
"""

import customtkinter as ctk
from tkinter import filedialog, messagebox
import threading
import cv2
from PIL import Image, ImageTk
import numpy as np
import os
import time
from datetime import datetime

# Import emotion detectors
from utils.face_processor import FaceEmotionDetector
from utils.text_processor import TextEmotionDetector
from utils.voice_emotion import VoiceEmotionDetector, RealTimeVoiceAnalyzer

# Set appearance mode
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class EmotionApp(ctk.CTk):
    """Main Emotion Detection Application"""
    
    def __init__(self):
        super().__init__()
        
        # Window configuration
        self.title("🎭 AI Emotion Detector")
        self.geometry("1200x800")
        self.minsize(1000, 700)
        
        # Configure grid
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # Initialize detectors (lazy loading)
        self.face_detector = None
        self.text_detector = None
        self.voice_detector = None
        self.realtime_analyzer = None
        
        # State variables
        self.camera_active = False
        self.cap = None
        self.voice_recording = False
        self.current_emotion = None
        self.detected_faces = []  # Store detected face boxes
        self.current_face_emotion = None  # Current detected emotion
        
        # Face cascade for rectangle detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Emotion colors
        self.emotion_colors = {
            'angry': '#FF4444',
            'disgust': '#9932CC',
            'fear': '#800080',
            'happy': '#FFD700',
            'neutral': '#4169E1',
            'sad': '#4682B4',
            'surprise': '#FF6347',
            'calm': '#32CD32',
            'contempt': '#FF8C00'
        }
        
        # Create UI
        self._create_sidebar()
        self._create_main_content()
        
        # Show face tab by default
        self.show_frame("face")
        
    def _create_sidebar(self):
        """Create sidebar navigation"""
        self.sidebar = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(10, weight=1)
        
        # Logo/Title
        self.logo_label = ctk.CTkLabel(
            self.sidebar, 
            text="🎭 Emotion AI",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(30, 30))
        
        # Navigation buttons
        self.nav_buttons = {}
        
        nav_items = [
            ("👤 Face Detection", "face", self._show_face_tab),
            ("🎤 Voice Detection", "voice", self._show_voice_tab),
            ("📝 Text Detection", "text", self._show_text_tab),
            ("📊 Analytics", "analytics", self._show_analytics_tab),
        ]
        
        for i, (text, name, command) in enumerate(nav_items):
            btn = ctk.CTkButton(
                self.sidebar,
                text=text,
                font=ctk.CTkFont(size=14),
                height=45,
                corner_radius=10,
                command=command,
                fg_color="transparent",
                text_color=("gray10", "gray90"),
                hover_color=("gray70", "gray30"),
                anchor="w"
            )
            btn.grid(row=i+1, column=0, padx=15, pady=5, sticky="ew")
            self.nav_buttons[name] = btn
        
        # Theme toggle
        self.theme_label = ctk.CTkLabel(self.sidebar, text="Theme:", anchor="w")
        self.theme_label.grid(row=11, column=0, padx=20, pady=(10, 0), sticky="w")
        
        self.theme_switch = ctk.CTkSwitch(
            self.sidebar,
            text="Dark Mode",
            command=self._toggle_theme,
            onvalue="dark",
            offvalue="light"
        )
        self.theme_switch.grid(row=12, column=0, padx=20, pady=(5, 20), sticky="w")
        self.theme_switch.select()  # Default to dark mode
        
    def _create_main_content(self):
        """Create main content area with tabs"""
        self.main_frame = ctk.CTkFrame(self, corner_radius=10)
        self.main_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(0, weight=1)
        
        # Create frames for each tab
        self.frames = {}
        self._create_face_frame()
        self._create_voice_frame()
        self._create_text_frame()
        self._create_analytics_frame()
        
    def _create_face_frame(self):
        """Create face detection frame"""
        frame = ctk.CTkFrame(self.main_frame)
        self.frames["face"] = frame
        
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_columnconfigure(1, weight=1)
        frame.grid_rowconfigure(1, weight=1)
        
        # Title
        title = ctk.CTkLabel(
            frame,
            text="👤 Face Emotion Detection",
            font=ctk.CTkFont(size=28, weight="bold")
        )
        title.grid(row=0, column=0, columnspan=2, pady=(20, 10))
        
        # Left panel - Camera/Image view
        left_panel = ctk.CTkFrame(frame)
        left_panel.grid(row=1, column=0, padx=20, pady=20, sticky="nsew")
        left_panel.grid_columnconfigure(0, weight=1)
        left_panel.grid_rowconfigure(0, weight=1)
        
        # Camera display
        self.camera_label = ctk.CTkLabel(
            left_panel,
            text="📷 Camera Preview\nClick 'Start Camera' to begin",
            font=ctk.CTkFont(size=16),
            width=500,
            height=400
        )
        self.camera_label.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        
        # Camera controls
        controls = ctk.CTkFrame(left_panel)
        controls.grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        
        self.camera_btn = ctk.CTkButton(
            controls,
            text="▶️ Start Camera",
            font=ctk.CTkFont(size=14),
            command=self._toggle_camera,
            width=150
        )
        self.camera_btn.pack(side="left", padx=10, pady=10)
        
        self.capture_btn = ctk.CTkButton(
            controls,
            text="📸 Capture",
            font=ctk.CTkFont(size=14),
            command=self._capture_image,
            width=120,
            state="disabled"
        )
        self.capture_btn.pack(side="left", padx=10, pady=10)
        
        self.upload_btn = ctk.CTkButton(
            controls,
            text="📁 Upload Image",
            font=ctk.CTkFont(size=14),
            command=self._upload_image,
            width=140
        )
        self.upload_btn.pack(side="left", padx=10, pady=10)
        
        # Right panel - Results
        right_panel = ctk.CTkFrame(frame)
        right_panel.grid(row=1, column=1, padx=20, pady=20, sticky="nsew")
        right_panel.grid_columnconfigure(0, weight=1)
        
        result_title = ctk.CTkLabel(
            right_panel,
            text="Detection Results",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        result_title.grid(row=0, column=0, pady=(20, 10))
        
        # Emotion display
        self.face_emotion_label = ctk.CTkLabel(
            right_panel,
            text="😐",
            font=ctk.CTkFont(size=80)
        )
        self.face_emotion_label.grid(row=1, column=0, pady=10)
        
        self.face_emotion_text = ctk.CTkLabel(
            right_panel,
            text="No emotion detected",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        self.face_emotion_text.grid(row=2, column=0, pady=10)
        
        self.face_confidence = ctk.CTkProgressBar(right_panel, width=300)
        self.face_confidence.grid(row=3, column=0, pady=10)
        self.face_confidence.set(0)
        
        self.face_confidence_label = ctk.CTkLabel(
            right_panel,
            text="Confidence: 0%",
            font=ctk.CTkFont(size=14)
        )
        self.face_confidence_label.grid(row=4, column=0, pady=5)
        
        # Emotion probabilities
        self.face_probs_frame = ctk.CTkFrame(right_panel)
        self.face_probs_frame.grid(row=5, column=0, pady=20, padx=20, sticky="ew")
        
    def _create_voice_frame(self):
        """Create voice detection frame"""
        frame = ctk.CTkFrame(self.main_frame)
        self.frames["voice"] = frame
        
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_columnconfigure(1, weight=1)
        frame.grid_rowconfigure(1, weight=1)
        
        # Title
        title = ctk.CTkLabel(
            frame,
            text="🎤 Voice Emotion Detection",
            font=ctk.CTkFont(size=28, weight="bold")
        )
        title.grid(row=0, column=0, columnspan=2, pady=(20, 10))
        
        # Left panel - Recording controls
        left_panel = ctk.CTkFrame(frame)
        left_panel.grid(row=1, column=0, padx=20, pady=20, sticky="nsew")
        left_panel.grid_columnconfigure(0, weight=1)
        
        # Microphone icon
        self.mic_label = ctk.CTkLabel(
            left_panel,
            text="🎙️",
            font=ctk.CTkFont(size=100)
        )
        self.mic_label.grid(row=0, column=0, pady=(40, 20))
        
        self.voice_status = ctk.CTkLabel(
            left_panel,
            text="Ready to record",
            font=ctk.CTkFont(size=18)
        )
        self.voice_status.grid(row=1, column=0, pady=10)
        
        # Recording timer
        self.voice_timer = ctk.CTkLabel(
            left_panel,
            text="00:00",
            font=ctk.CTkFont(size=36, weight="bold")
        )
        self.voice_timer.grid(row=2, column=0, pady=20)
        
        # Duration slider
        duration_frame = ctk.CTkFrame(left_panel)
        duration_frame.grid(row=3, column=0, pady=10, padx=20, sticky="ew")
        
        ctk.CTkLabel(
            duration_frame,
            text="Recording Duration (seconds):",
            font=ctk.CTkFont(size=12)
        ).pack(pady=(10, 5))
        
        self.duration_slider = ctk.CTkSlider(
            duration_frame,
            from_=1,
            to=10,
            number_of_steps=9,
            command=self._update_duration_label
        )
        self.duration_slider.pack(pady=5, padx=20, fill="x")
        self.duration_slider.set(3)
        
        self.duration_label = ctk.CTkLabel(
            duration_frame,
            text="3 seconds",
            font=ctk.CTkFont(size=12)
        )
        self.duration_label.pack(pady=(5, 10))
        
        # Control buttons
        controls = ctk.CTkFrame(left_panel)
        controls.grid(row=4, column=0, pady=20, padx=20, sticky="ew")
        
        self.record_btn = ctk.CTkButton(
            controls,
            text="🎤 Start Recording",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=50,
            command=self._toggle_recording,
            fg_color="#E74C3C",
            hover_color="#C0392B"
        )
        self.record_btn.pack(pady=10, padx=20, fill="x")
        
        self.upload_audio_btn = ctk.CTkButton(
            controls,
            text="📁 Upload Audio File",
            font=ctk.CTkFont(size=14),
            height=40,
            command=self._upload_audio
        )
        self.upload_audio_btn.pack(pady=10, padx=20, fill="x")
        
        self.realtime_btn = ctk.CTkButton(
            controls,
            text="⚡ Real-time Analysis",
            font=ctk.CTkFont(size=14),
            height=40,
            command=self._toggle_realtime_analysis,
            fg_color="#27AE60",
            hover_color="#1E8449"
        )
        self.realtime_btn.pack(pady=10, padx=20, fill="x")
        
        # Right panel - Results
        right_panel = ctk.CTkFrame(frame)
        right_panel.grid(row=1, column=1, padx=20, pady=20, sticky="nsew")
        right_panel.grid_columnconfigure(0, weight=1)
        
        result_title = ctk.CTkLabel(
            right_panel,
            text="Voice Analysis Results",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        result_title.grid(row=0, column=0, pady=(20, 10))
        
        # Emotion display
        self.voice_emotion_label = ctk.CTkLabel(
            right_panel,
            text="😐",
            font=ctk.CTkFont(size=80)
        )
        self.voice_emotion_label.grid(row=1, column=0, pady=10)
        
        self.voice_emotion_text = ctk.CTkLabel(
            right_panel,
            text="Record to analyze",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        self.voice_emotion_text.grid(row=2, column=0, pady=10)
        
        self.voice_confidence = ctk.CTkProgressBar(right_panel, width=300)
        self.voice_confidence.grid(row=3, column=0, pady=10)
        self.voice_confidence.set(0)
        
        self.voice_confidence_label = ctk.CTkLabel(
            right_panel,
            text="Confidence: 0%",
            font=ctk.CTkFont(size=14)
        )
        self.voice_confidence_label.grid(row=4, column=0, pady=5)
        
        # Emotion chart
        self.voice_probs_frame = ctk.CTkScrollableFrame(right_panel, height=200)
        self.voice_probs_frame.grid(row=5, column=0, pady=20, padx=20, sticky="ew")
        
    def _create_text_frame(self):
        """Create text detection frame"""
        frame = ctk.CTkFrame(self.main_frame)
        self.frames["text"] = frame
        
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_columnconfigure(1, weight=1)
        frame.grid_rowconfigure(1, weight=1)
        
        # Title
        title = ctk.CTkLabel(
            frame,
            text="📝 Text Emotion Detection",
            font=ctk.CTkFont(size=28, weight="bold")
        )
        title.grid(row=0, column=0, columnspan=2, pady=(20, 10))
        
        # Left panel - Text input
        left_panel = ctk.CTkFrame(frame)
        left_panel.grid(row=1, column=0, padx=20, pady=20, sticky="nsew")
        left_panel.grid_columnconfigure(0, weight=1)
        left_panel.grid_rowconfigure(1, weight=1)
        
        input_label = ctk.CTkLabel(
            left_panel,
            text="Enter your text below:",
            font=ctk.CTkFont(size=16)
        )
        input_label.grid(row=0, column=0, pady=(20, 10), padx=20, sticky="w")
        
        self.text_input = ctk.CTkTextbox(
            left_panel,
            font=ctk.CTkFont(size=14),
            height=300
        )
        self.text_input.grid(row=1, column=0, pady=10, padx=20, sticky="nsew")
        self.text_input.insert("1.0", "Type your message here to analyze the emotion...")
        
        # Analyze button
        self.analyze_text_btn = ctk.CTkButton(
            left_panel,
            text="🔍 Analyze Emotion",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=50,
            command=self._analyze_text
        )
        self.analyze_text_btn.grid(row=2, column=0, pady=20, padx=20, sticky="ew")
        
        # Sample texts
        samples_frame = ctk.CTkFrame(left_panel)
        samples_frame.grid(row=3, column=0, pady=10, padx=20, sticky="ew")
        
        ctk.CTkLabel(
            samples_frame,
            text="Quick samples:",
            font=ctk.CTkFont(size=12)
        ).pack(pady=(10, 5))
        
        sample_texts = [
            ("😊 Happy", "I'm so happy today! Everything is wonderful!"),
            ("😢 Sad", "I feel so alone and sad. Nothing seems to work out."),
            ("😠 Angry", "This is absolutely frustrating! I can't believe this happened!"),
            ("😨 Fear", "I'm really scared about what might happen tomorrow.")
        ]
        
        for emoji, text in sample_texts:
            btn = ctk.CTkButton(
                samples_frame,
                text=emoji,
                width=80,
                command=lambda t=text: self._set_sample_text(t)
            )
            btn.pack(side="left", padx=5, pady=10)
        
        # Right panel - Results
        right_panel = ctk.CTkFrame(frame)
        right_panel.grid(row=1, column=1, padx=20, pady=20, sticky="nsew")
        right_panel.grid_columnconfigure(0, weight=1)
        
        result_title = ctk.CTkLabel(
            right_panel,
            text="Analysis Results",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        result_title.grid(row=0, column=0, pady=(20, 10))
        
        # Emotion display
        self.text_emotion_label = ctk.CTkLabel(
            right_panel,
            text="😐",
            font=ctk.CTkFont(size=80)
        )
        self.text_emotion_label.grid(row=1, column=0, pady=10)
        
        self.text_emotion_text = ctk.CTkLabel(
            right_panel,
            text="Enter text to analyze",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        self.text_emotion_text.grid(row=2, column=0, pady=10)
        
        self.text_confidence = ctk.CTkProgressBar(right_panel, width=300)
        self.text_confidence.grid(row=3, column=0, pady=10)
        self.text_confidence.set(0)
        
        self.text_confidence_label = ctk.CTkLabel(
            right_panel,
            text="Confidence: 0%",
            font=ctk.CTkFont(size=14)
        )
        self.text_confidence_label.grid(row=4, column=0, pady=5)
        
        # Method info
        self.text_method_label = ctk.CTkLabel(
            right_panel,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        self.text_method_label.grid(row=5, column=0, pady=10)
        
        # Emotion probabilities
        self.text_probs_frame = ctk.CTkScrollableFrame(right_panel, height=200)
        self.text_probs_frame.grid(row=6, column=0, pady=20, padx=20, sticky="ew")
        
    def _create_analytics_frame(self):
        """Create analytics frame"""
        frame = ctk.CTkFrame(self.main_frame)
        self.frames["analytics"] = frame
        
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(1, weight=1)
        
        # Title
        title = ctk.CTkLabel(
            frame,
            text="📊 Emotion Analytics",
            font=ctk.CTkFont(size=28, weight="bold")
        )
        title.grid(row=0, column=0, pady=(20, 10))
        
        # Analytics content
        content = ctk.CTkFrame(frame)
        content.grid(row=1, column=0, padx=40, pady=20, sticky="nsew")
        content.grid_columnconfigure((0, 1), weight=1)
        content.grid_rowconfigure((0, 1), weight=1)
        
        # Stats cards
        cards = [
            ("Total Analyses", "0", "📈"),
            ("Most Common Emotion", "N/A", "🎯"),
            ("Average Confidence", "0%", "📊"),
            ("Session Duration", "00:00:00", "⏱️")
        ]
        
        self.stat_labels = {}
        for i, (title, value, icon) in enumerate(cards):
            row, col = divmod(i, 2)
            card = self._create_stat_card(content, icon, title, value)
            card.grid(row=row, column=col, padx=20, pady=20, sticky="nsew")
            self.stat_labels[title] = card.winfo_children()[2]  # Value label
        
        # Export button
        export_btn = ctk.CTkButton(
            frame,
            text="📤 Export Results",
            font=ctk.CTkFont(size=14),
            command=self._export_results
        )
        export_btn.grid(row=2, column=0, pady=20)
        
    def _create_stat_card(self, parent, icon, title, value):
        """Create a statistics card"""
        card = ctk.CTkFrame(parent, corner_radius=15)
        
        icon_label = ctk.CTkLabel(
            card,
            text=icon,
            font=ctk.CTkFont(size=40)
        )
        icon_label.pack(pady=(20, 10))
        
        title_label = ctk.CTkLabel(
            card,
            text=title,
            font=ctk.CTkFont(size=14),
            text_color="gray"
        )
        title_label.pack()
        
        value_label = ctk.CTkLabel(
            card,
            text=value,
            font=ctk.CTkFont(size=24, weight="bold")
        )
        value_label.pack(pady=(10, 20))
        
        return card
    
    # Navigation methods
    def show_frame(self, name):
        """Show a specific frame and hide others"""
        for frame in self.frames.values():
            frame.grid_forget()
        
        self.frames[name].grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        # Update navigation button styles
        for btn_name, btn in self.nav_buttons.items():
            if btn_name == name:
                btn.configure(fg_color=("gray75", "gray25"))
            else:
                btn.configure(fg_color="transparent")
    
    def _show_face_tab(self):
        self.show_frame("face")
        
    def _show_voice_tab(self):
        self.show_frame("voice")
        
    def _show_text_tab(self):
        self.show_frame("text")
        
    def _show_analytics_tab(self):
        self.show_frame("analytics")
    
    def _toggle_theme(self):
        """Toggle between light and dark mode"""
        if self.theme_switch.get() == "dark":
            ctk.set_appearance_mode("dark")
        else:
            ctk.set_appearance_mode("light")
    
    # Face detection methods
    def _toggle_camera(self):
        """Toggle camera on/off"""
        if self.camera_active:
            self._stop_camera()
        else:
            self._start_camera()
    
    def _start_camera(self):
        """Start camera feed"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Cannot access camera")
                return
            
            self.camera_active = True
            self.camera_btn.configure(text="⏹️ Stop Camera")
            self.capture_btn.configure(state="normal")
            
            # Initialize face detector if needed
            if self.face_detector is None:
                self.face_detector = FaceEmotionDetector()
            
            self._update_camera()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start camera: {e}")
    
    def _stop_camera(self):
        """Stop camera feed"""
        self.camera_active = False
        self.camera_btn.configure(text="▶️ Start Camera")
        self.capture_btn.configure(state="disabled")
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.camera_label.configure(image=None, text="📷 Camera Preview\nClick 'Start Camera' to begin")
    
    def _update_camera(self):
        """Update camera frame"""
        if self.camera_active and self.cap:
            ret, frame = self.cap.read()
            if ret:
                # Detect faces and draw rectangles
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(30, 30))
                
                # Store detected faces
                self.detected_faces = faces
                
                # Get emotion color
                emotion_color = (0, 255, 0)  # Default green
                emotion_text = ""
                if self.current_face_emotion:
                    emotion = self.current_face_emotion.get('emotion', '')
                    confidence = self.current_face_emotion.get('confidence', 0)
                    emotion_text = f"{emotion.capitalize()}: {confidence:.0%}"
                    
                    # Color based on emotion
                    color_map = {
                        'angry': (0, 0, 255),      # Red
                        'disgust': (128, 0, 128),  # Purple
                        'fear': (128, 0, 128),     # Purple
                        'happy': (0, 255, 255),    # Yellow
                        'neutral': (255, 165, 0),  # Orange
                        'sad': (255, 0, 0),        # Blue
                        'surprise': (0, 255, 255), # Yellow
                    }
                    emotion_color = color_map.get(emotion, (0, 255, 0))
                
                # Draw rectangles around faces
                for (x, y, w, h) in faces:
                    # Draw rectangle
                    cv2.rectangle(frame, (x, y), (x+w, y+h), emotion_color, 3)
                    
                    # Draw emotion label background
                    if emotion_text:
                        label_size = cv2.getTextSize(emotion_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                        cv2.rectangle(frame, (x, y - 35), (x + label_size[0] + 10, y), emotion_color, -1)
                        cv2.putText(frame, emotion_text, (x + 5, y - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    
                    # Draw corner accents for modern look
                    corner_len = 20
                    thickness = 3
                    # Top-left
                    cv2.line(frame, (x, y), (x + corner_len, y), emotion_color, thickness + 2)
                    cv2.line(frame, (x, y), (x, y + corner_len), emotion_color, thickness + 2)
                    # Top-right
                    cv2.line(frame, (x + w, y), (x + w - corner_len, y), emotion_color, thickness + 2)
                    cv2.line(frame, (x + w, y), (x + w, y + corner_len), emotion_color, thickness + 2)
                    # Bottom-left
                    cv2.line(frame, (x, y + h), (x + corner_len, y + h), emotion_color, thickness + 2)
                    cv2.line(frame, (x, y + h), (x, y + h - corner_len), emotion_color, thickness + 2)
                    # Bottom-right
                    cv2.line(frame, (x + w, y + h), (x + w - corner_len, y + h), emotion_color, thickness + 2)
                    cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_len), emotion_color, thickness + 2)
                
                # Convert to RGB for display
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect emotions (every 10 frames for performance)
                if hasattr(self, '_frame_count'):
                    self._frame_count += 1
                else:
                    self._frame_count = 0
                
                if self._frame_count % 10 == 0 and len(faces) > 0:
                    self._process_face_frame(frame)
                
                # Convert to PhotoImage
                image = Image.fromarray(frame_rgb)
                image = image.resize((500, 400), Image.Resampling.LANCZOS)
                photo = ctk.CTkImage(light_image=image, dark_image=image, size=(500, 400))
                
                self.camera_label.configure(image=photo, text="")
                self.camera_label.image = photo
            
            self.after(30, self._update_camera)
    
    def _process_face_frame(self, frame):
        """Process face in frame for emotion detection"""
        try:
            # Save temp frame
            temp_path = "temp_frame.jpg"
            cv2.imwrite(temp_path, frame)
            
            # Detect emotion
            result = self.face_detector.predict_emotion(temp_path)
            
            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            if isinstance(result, list) and len(result) > 0:
                self.current_face_emotion = result[0]  # Store for rectangle display
                self._update_face_result(result[0])
                
        except Exception as e:
            print(f"Face processing error: {e}")
    
    def _capture_image(self):
        """Capture current frame"""
        if self.cap and self.camera_active:
            ret, frame = self.cap.read()
            if ret:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"capture_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                messagebox.showinfo("Success", f"Image saved as {filename}")
    
    def _upload_image(self):
        """Upload image for analysis"""
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if file_path:
            try:
                # Initialize detector if needed
                if self.face_detector is None:
                    self.face_detector = FaceEmotionDetector()
                
                # Show image
                image = Image.open(file_path)
                image = image.resize((500, 400), Image.Resampling.LANCZOS)
                photo = ctk.CTkImage(light_image=image, dark_image=image, size=(500, 400))
                self.camera_label.configure(image=photo, text="")
                self.camera_label.image = photo
                
                # Analyze
                result = self.face_detector.predict_emotion(file_path)
                
                if isinstance(result, list) and len(result) > 0:
                    self._update_face_result(result[0])
                    
            except Exception as e:
                messagebox.showerror("Error", f"Failed to analyze image: {e}")
    
    def _update_face_result(self, result):
        """Update face detection results"""
        emotion = result.get('emotion', 'unknown')
        confidence = result.get('confidence', 0)
        
        emoji_map = {
            'angry': '😠', 'disgust': '🤢', 'fear': '😨',
            'happy': '😊', 'neutral': '😐', 'sad': '😢',
            'surprise': '😲', 'contempt': '😏'
        }
        
        self.face_emotion_label.configure(text=emoji_map.get(emotion, '😐'))
        self.face_emotion_text.configure(
            text=emotion.capitalize(),
            text_color=self.emotion_colors.get(emotion, '#FFFFFF')
        )
        self.face_confidence.set(confidence)
        self.face_confidence_label.configure(text=f"Confidence: {confidence:.1%}")
        
        # Update probabilities
        self._update_probability_bars(
            self.face_probs_frame, 
            result.get('all_emotions', {})
        )
    
    # Voice detection methods
    def _update_duration_label(self, value):
        """Update duration label"""
        self.duration_label.configure(text=f"{int(value)} seconds")
    
    def _toggle_recording(self):
        """Toggle voice recording"""
        if self.voice_recording:
            self._stop_recording()
        else:
            self._start_recording()
    
    def _start_recording(self):
        """Start voice recording"""
        try:
            # Initialize detector if needed
            if self.voice_detector is None:
                self.voice_detector = VoiceEmotionDetector()
            
            self.voice_recording = True
            self.record_btn.configure(text="⏹️ Stop Recording", fg_color="#C0392B")
            self.voice_status.configure(text="Recording...")
            self.mic_label.configure(text="🔴")
            
            duration = int(self.duration_slider.get())
            
            # Start recording in thread
            thread = threading.Thread(target=self._record_audio, args=(duration,))
            thread.daemon = True
            thread.start()
            
            # Start timer
            self._recording_start = time.time()
            self._update_timer()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start recording: {e}")
            self._stop_recording()
    
    def _stop_recording(self):
        """Stop voice recording"""
        self.voice_recording = False
        self.record_btn.configure(text="🎤 Start Recording", fg_color="#E74C3C")
        self.voice_status.configure(text="Ready to record")
        self.mic_label.configure(text="🎙️")
    
    def _update_timer(self):
        """Update recording timer"""
        if self.voice_recording:
            elapsed = time.time() - self._recording_start
            mins, secs = divmod(int(elapsed), 60)
            self.voice_timer.configure(text=f"{mins:02d}:{secs:02d}")
            self.after(100, self._update_timer)
    
    def _record_audio(self, duration):
        """Record audio in background thread"""
        try:
            audio = self.voice_detector.record_audio(duration)
            result = self.voice_detector.predict_from_audio(audio)
            
            # Update UI from main thread
            self.after(0, lambda: self._update_voice_result(result))
            self.after(0, self._stop_recording)
            
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Error", f"Recording failed: {e}"))
            self.after(0, self._stop_recording)
    
    def _upload_audio(self):
        """Upload audio file for analysis"""
        file_path = filedialog.askopenfilename(
            filetypes=[("Audio files", "*.wav *.mp3 *.m4a *.ogg *.flac")]
        )
        
        if file_path:
            try:
                # Initialize detector if needed
                if self.voice_detector is None:
                    self.voice_detector = VoiceEmotionDetector()
                
                result = self.voice_detector.predict_from_file(file_path)
                self._update_voice_result(result)
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to analyze audio: {e}")
    
    def _toggle_realtime_analysis(self):
        """Toggle real-time voice analysis"""
        if self.realtime_analyzer and hasattr(self.realtime_analyzer, 'is_running') and self.realtime_analyzer.is_running:
            self.realtime_analyzer.stop_analysis()
            self.realtime_btn.configure(text="⚡ Real-time Analysis", fg_color="#27AE60")
            self.voice_status.configure(text="Ready to record")
        else:
            try:
                self.realtime_analyzer = RealTimeVoiceAnalyzer()
                self.realtime_analyzer.add_callback(
                    lambda r: self.after(0, lambda: self._update_voice_result(r))
                )
                self.realtime_analyzer.start_analysis()
                self.realtime_btn.configure(text="⏹️ Stop Real-time", fg_color="#C0392B")
                self.voice_status.configure(text="Real-time analysis active...")
            except Exception as e:
                messagebox.showerror("Error", f"Real-time analysis failed: {e}")
    
    def _update_voice_result(self, result):
        """Update voice detection results"""
        emotion = result.get('emotion', 'unknown')
        confidence = result.get('confidence', 0)
        
        emoji_map = {
            'angry': '😠', 'calm': '😌', 'disgust': '🤢', 'fear': '😨',
            'happy': '😊', 'neutral': '😐', 'sad': '😢', 'surprise': '😲'
        }
        
        self.voice_emotion_label.configure(text=emoji_map.get(emotion, '😐'))
        self.voice_emotion_text.configure(
            text=emotion.capitalize(),
            text_color=self.emotion_colors.get(emotion, '#FFFFFF')
        )
        self.voice_confidence.set(confidence)
        self.voice_confidence_label.configure(text=f"Confidence: {confidence:.1%}")
        
        # Update probabilities
        self._update_probability_bars(
            self.voice_probs_frame, 
            result.get('all_probabilities', {})
        )
    
    # Text detection methods
    def _set_sample_text(self, text):
        """Set sample text"""
        self.text_input.delete("1.0", "end")
        self.text_input.insert("1.0", text)
    
    def _analyze_text(self):
        """Analyze text for emotion"""
        text = self.text_input.get("1.0", "end").strip()
        
        if not text or text == "Type your message here to analyze the emotion...":
            messagebox.showwarning("Warning", "Please enter some text to analyze")
            return
        
        try:
            # Initialize detector if needed
            if self.text_detector is None:
                self.text_detector = TextEmotionDetector()
            
            result = self.text_detector.predict_emotion(text)
            self._update_text_result(result)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to analyze text: {e}")
    
    def _update_text_result(self, result):
        """Update text detection results"""
        emotion = result.get('emotion', 'unknown')
        confidence = result.get('confidence', 0)
        method = result.get('method', 'unknown')
        
        emoji_map = {
            'angry': '😠', 'anger': '😠', 'disgust': '🤢', 'fear': '😨',
            'happy': '😊', 'joy': '😊', 'neutral': '😐', 'sad': '😢',
            'sadness': '😢', 'surprise': '😲'
        }
        
        self.text_emotion_label.configure(text=emoji_map.get(emotion, '😐'))
        self.text_emotion_text.configure(
            text=emotion.capitalize(),
            text_color=self.emotion_colors.get(emotion, '#FFFFFF')
        )
        self.text_confidence.set(confidence)
        self.text_confidence_label.configure(text=f"Confidence: {confidence:.1%}")
        self.text_method_label.configure(text=f"Analysis method: {method}")
        
        # Update probabilities
        self._update_probability_bars(
            self.text_probs_frame, 
            result.get('all_emotions', {})
        )
    
    def _update_probability_bars(self, frame, probabilities):
        """Update probability bars in frame"""
        # Clear existing widgets
        for widget in frame.winfo_children():
            widget.destroy()
        
        if not probabilities:
            return
        
        # Sort by probability
        sorted_probs = sorted(probabilities.items(), key=lambda x: -x[1])
        
        for emotion, prob in sorted_probs:
            row = ctk.CTkFrame(frame)
            row.pack(fill="x", pady=2)
            
            label = ctk.CTkLabel(
                row,
                text=f"{emotion.capitalize()}:",
                width=100,
                anchor="w"
            )
            label.pack(side="left", padx=5)
            
            bar = ctk.CTkProgressBar(row, width=150)
            bar.pack(side="left", padx=5)
            bar.set(prob if isinstance(prob, float) and prob <= 1 else prob / 100)
            
            value = ctk.CTkLabel(
                row,
                text=f"{prob:.1%}" if isinstance(prob, float) and prob <= 1 else f"{prob:.1f}%",
                width=60
            )
            value.pack(side="left", padx=5)
    
    def _export_results(self):
        """Export analysis results"""
        messagebox.showinfo("Export", "Export feature will save all analysis results to a file.")
    
    def on_closing(self):
        """Clean up on window close"""
        if self.camera_active:
            self._stop_camera()
        
        if self.realtime_analyzer:
            try:
                self.realtime_analyzer.stop_analysis()
            except:
                pass
        
        if self.voice_detector:
            try:
                self.voice_detector.cleanup()
            except:
                pass
        
        self.destroy()


def main():
    """Main entry point"""
    app = EmotionApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    main()
