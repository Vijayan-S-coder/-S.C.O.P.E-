# S.C.O.P.E - Smart Crowd Observation & Protection Engine 🎯

<div align="center">

![S.C.O.P.E Banner](https://img.shields.io/badge/S.C.O.P.E-Festival%20Monitor-blueviolet?style=for-the-badge&logo=eye&logoColor=cyan)

**A competition-ready, real-time crowd monitoring and medical emergency detection system powered by YOLOv8 Pose Estimation, BotSORT Tracking, and a Cyberpunk-themed UI.**

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8s--Pose-Ultralytics-FF6F61?style=flat-square)](https://ultralytics.com/)
[![License](https://img.shields.io/badge/License-MIT-00C853?style=flat-square)](LICENSE)

</div>

---

## 🌟 What's New: Festival Mode

S.C.O.P.E now includes a **Festival Mode** specifically designed for large outdoor events like concerts, festivals, and public gatherings with advanced crowd dynamics analysis.

---

## 🚀 Features

### 🎯 Core Detection Engine
| Feature | Description |
|---------|-------------|
| **YOLOv8s-Pose** | Small model for better small-object detection with 17 keypoints |
| **BotSORT Tracking** | Persistent unique IDs across frames with occlusion handling |
| **High-Res Processing** | AI runs on original frame (up to 4K), resize only for display |
| **imgsz=1280** | Optimized inference size for dense crowd detection |

### 🎪 Festival Mode - Smart Crowd Dynamics
| Feature | Description |
|---------|-------------|
| **Static Object Filter** | Tracks movement over 100 frames; objects moving <30px are marked STATIC (gray) and excluded from count |
| **Flow Analysis** | Calculates average crowd speed (pixels/frame) for movement tracking |
| **Stagnation Detection** | Alerts when crowd is dense AND stuck (not just high count) |
| **Dynamic Status** | SAFE → MONITORING → HIGH FLOW → CRUSH WARNING |

### 🩺 Robust Fall Detection
| Feature | Description |
|---------|-------------|
| **Aspect-Ratio Logic** | Resolution-independent (works on 720p to 4K) |
| **Rule 1: Bbox Ratio** | `width/height > 1.1` (person is horizontal) |
| **Rule 2: Skeleton Angle** | Neck-to-ankle angle > 45° from vertical |
| **Rule 3: Compression** | `height < width × 0.8` (vertically compressed) |
| **Combined Verification** | `(Rule1 AND Rule3) OR (Rule2 AND Rule3)` |
| **30-Frame Timer** | Requires ~1 second of fall pose to confirm |

### 🌃 Cyberpunk UI
| Element | Description |
|---------|-------------|
| **Glassmorphism Sidebar** | Semi-transparent black with noise texture |
| **Neon Theme** | Cyan borders, magenta accents, animated elements |
| **Radar Animation** | Spinning radar in bottom-right corner |
| **Targeting System** | Crosshairs on alerts + dotted lines to sidebar |
| **Futuristic Font** | `cv2.FONT_HERSHEY_DUPLEX` throughout |

---

## 🚦 Alert States

| Status | Condition | Color | Action |
|--------|-----------|-------|--------|
| **SAFE** | Density < 30% AND Flow ≥ 2 px/f | 🟢 Green | Normal monitoring |
| **MONITORING** | Transitional state | 🔵 Cyan | Increased attention |
| **HIGH FLOW** | Density > 40% BUT Flow ≥ 2 px/f | 🟡 Yellow | Crowd moving, watch closely |
| **CRUSH WARNING** | Density > 40% AND Flow < 2 px/f | 🔴 Red | **CRITICAL: Stagnant crowd!** |
| **MEDICAL EMERGENCY** | Fall confirmed for 30 frames | 🟣 Purple | **Dispatch medical team** |

---

## 📋 Requirements

- Python 3.8+
- CUDA GPU (recommended) or CPU
- Webcam or video file for testing

## 🛠️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/SCOPE.git
cd SCOPE

# 2. Create virtual environment
python -m venv venv

# 3. Activate (choose your OS)
# Windows PowerShell:
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
.\venv\Scripts\Activate.ps1

# Windows CMD:
venv\Scripts\activate.bat

# Linux/macOS:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

## 🎮 Usage

### Configure Input Source

**For Webcam:**
```python
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
```

**For Video File:**
```python
cap = cv2.VideoCapture('your_video.mp4')
```

### Run
```bash
python main.py
```

Press **Q** to exit.

---

## 🖥️ UI Components

### Status Bar (Top)
| Element | Description |
|---------|-------------|
| **ZONE** | People count inside ROI (excludes static objects) |
| **FLOW** | Average crowd speed (px/frame) |
| **DENSITY** | Occupancy percentage of ROI |
| **STATUS** | Current alert state |
| **STATIC** | Count of filtered static objects |

### Bounding Box Colors
| Color | Meaning |
|-------|---------|
| 🟢 **Green** | Safe - normal movement |
| 🟡 **Yellow** | High Flow - dense but moving |
| 🔴 **Red** | Crush Warning - dense and stuck |
| 🟠 **Orange** | Fall Verifying - potential fall |
| 🟣 **Magenta** | Fall Confirmed - MEDICAL EMERGENCY |
| ⚫ **Gray** | Static Object - filtered out |

### Sidebar Dashboard
- **S.C.O.P.E Header** with "FESTIVAL MODE" badge
- System Status with pulsing indicator
- Resolution display
- Total Persons Scanned (unique IDs)
- Active Tracks (excluding static)
- Static Objects count
- Crowd Level indicator
- Average Flow rate
- Density with progress bar
- Alert Log (last 4 alerts)
- Spinning Radar animation

### Visual Targeting System
- **Crosshairs** appear on fall victims and stagnation zones
- **Dotted lines** connect alerts to their locations
- **Flashing effect** for critical alerts

---

## ⚙️ Configuration

### Detection Parameters
```python
model.track(
    frame,
    imgsz=1280,        # High-res inference
    conf=0.25,         # Low threshold for crowds
    iou=0.7,           # Allow overlapping boxes
    tracker='botsort.yaml',
    persist=True
)
```

### Festival Mode Thresholds
| Parameter | Value | Description |
|-----------|-------|-------------|
| `HISTORY_LENGTH` | 100 frames | ~3 seconds at 30fps |
| `STATIC_THRESHOLD` | 30 pixels | Movement below this = static |
| Flow Stagnation | < 2 px/f | Crowd considered stuck |
| Density Threshold | > 40% | Triggers HIGH FLOW or CRUSH |

### Fall Detection Rules
| Rule | Condition | Description |
|------|-----------|-------------|
| Rule 1 | `aspect_ratio > 1.1` | Width 10%+ larger than height |
| Rule 2 | `skeleton_angle > 45°` | Body tilted from vertical |
| Rule 3 | `h < w × 0.8` | Vertically compressed |
| Confirmation | 30 frames | ~1 second of sustained pose |

---

## 📁 Project Structure

```
SCOPE/
├── main.py              # Main application (Festival Mode)
├── yolov8s-pose.pt      # YOLOv8 Small pose model
├── requirements.txt     # Python dependencies
├── README.md            # This documentation
├── LICENSE              # MIT License
├── .gitignore           # Git ignore rules
└── runs/                # YOLO output folder (gitignored)
```

---

## 🔍 Algorithm Deep Dive

### Static Object Filter
```
For each Track ID:
  1. Store position history (last 100 frames)
  2. Calculate total movement = distance(first_pos, last_pos)
  3. If movement < 30 pixels:
     → Mark as STATIC (gray box)
     → Exclude from crowd count
     → Exclude from flow calculation
```

### Stagnation vs Flow Detection
```
Calculate:
  - occupancy_rate = (sum of person areas / ROI area) × 100
  - avg_crowd_speed = mean(all track speeds in ROI)

Decision:
  IF occupancy > 40% AND speed < 2:
    → CRUSH WARNING (Red) - Dense AND stuck!
  ELIF occupancy > 40% AND speed ≥ 2:
    → HIGH FLOW (Yellow) - Dense but moving
  ELIF occupancy < 30%:
    → SAFE (Green)
  ELSE:
    → MONITORING (Cyan)
```

### Fall Detection (Aspect-Ratio Logic)
```
For each person:
  1. aspect_ratio = width / height
  2. rule1_wide = aspect_ratio > 1.1
  3. rule3_compressed = height < width × 0.8
  
  4. If skeleton available:
     - Calculate neck (midpoint of shoulders)
     - Calculate ankle midpoint
     - skeleton_angle = arctan(|dx| / |dy|)
     - rule2_angle = angle > 45° (or > 60° alone)
  
  5. is_fall = (rule1 AND rule3) OR (rule2 AND rule3)
  
  6. If is_fall for 30 consecutive frames:
     → CONFIRMED FALL (Purple + MEDICAL EMERGENCY)
```

---

## 🏆 Competition-Ready Features

- ✅ **Resolution-Independent** - Works on 720p, 1080p, 4K without retuning
- ✅ **Static Filtering** - Eliminates posters, photos, mannequins
- ✅ **Flow Analysis** - Detects dangerous stagnation, not just density
- ✅ **Robust Fall Logic** - Aspect-ratio based, no pixel hardcoding
- ✅ **30-Frame Verification** - Eliminates false fall alerts
- ✅ **Visual Targeting** - Crosshairs show exactly where to look
- ✅ **Cyberpunk UI** - Professional, futuristic appearance
- ✅ **Real-time Performance** - Optimized for live monitoring

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - State-of-the-art detection
- [OpenCV](https://opencv.org/) - Computer vision foundation
- [cvzone](https://github.com/cvzone/cvzone) - CV helper library
- [BotSORT](https://github.com/NirAharon/BoT-SORT) - Multi-object tracking

---

<div align="center">

**S.C.O.P.E** - *Keeping festivals safe, one frame at a time.* 🎪

[![Made with Love](https://img.shields.io/badge/Made%20with-❤️-red?style=for-the-badge)](https://github.com/yourusername/SCOPE)

</div>
