# 🚀 Doomscroll Detector

**An AI-powered study companion that detects probable smartphone distractions and helps you stay focused.**

## 📌 About the Project

Doomscroll Detector is a computer vision-based productivity application designed to help students maintain focus during study sessions.

It uses a webcam to detect mobile phones and estimate possible phone interaction through object detection and hand tracking.

When probable phone usage is detected, the application triggers an audio warning and displays a funny reminder to return to studying.

The application also provides a dashboard to monitor study time, distraction events and focus performance.

## ✨ Features

- 📷 Live webcam monitoring
- 📱 Mobile phone detection using YOLOv8
- ✋ Hand tracking using MediaPipe
- 🚨 Probable phone interaction detection
- 🔊 Audio distraction alerts
- 😂 Funny warning messages
- ⏱️ Study session timer
- 📊 Focus score and distraction statistics
- 🗄️ SQLite database for local history
- 🌙 Dark-themed Streamlit dashboard
- 🔒 Local webcam processing

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Webcam access and image processing |
| YOLOv8 | Object and phone detection |
| MediaPipe | Hand tracking |
| Streamlit | Interactive dashboard |
| SQLite | Local database |
| Pygame | Audio alerts |

## 📂 Project Structure

```text
Doomscroll-Detector/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   └── alert.wav
│
├── data/
│   └── doomscroll.db
│
├── models/
│   ├── hand_landmarker.task
│   └── yolov8n.pt
│
├── alerts.py
├── app.py
├── database.py
├── detector.py
├── webcam.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

The virtual environment, Python cache and personal database files are excluded from Git.

## ⚙️ Installation and Setup

### Prerequisites

- Python version compatible with the dependencies
- Git
- Working webcam
- Windows 10/11 or another supported operating system

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Doomscroll-Detector.git
```

### 2. Navigate into the project

```bash
cd Doomscroll-Detector
```

### 3. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Run the application

```powershell
python -m streamlit run app.py
```

The dashboard should open in your browser.

## 🧠 How It Works

1. OpenCV captures frames from the webcam.
2. YOLOv8 detects mobile phones.
3. MediaPipe tracks hands.
4. The detection logic evaluates hand-phone proximity over multiple frames.
5. Probable phone interaction triggers an audio warning.
6. SQLite stores study sessions and distraction events.
7. Streamlit displays the monitoring statistics.

**Note:** Hand-phone proximity is an estimate, not definitive proof of phone usage. Detection accuracy depends on lighting, camera angle and visibility.

## 🔐 Privacy

- Webcam processing is performed locally.
- Webcam footage is not intentionally uploaded to cloud services.
- Study history is stored in a local SQLite database.
- Personal database files are excluded from the repository.

## 🚀 Future Improvements

- Improved phone-use classification
- Better false-positive reduction
- Weekly productivity reports
- Customizable detection sensitivity
- More detailed focus analytics

## 👨‍💻 Author

Developed as a computer vision and productivity project.

## ⭐ Support

If you find this project useful, give the repository a star!

Contributions and suggestions are welcome.

<!-- ## Project Structure
```text
Doomscroll-Detector/
├── app.py                  # Streamlit dashboard & live monitoring loop
├── detector.py             # YOLOv8n phone detection + MediaPipe hand proximity
├── database.py             # SQLite session & distraction event storage
├── alerts.py               # Cooldown, mute, funny warnings & sound playback
├── webcam.py               # Original webcam sanity check (unchanged)
├── assets/alert.wav        # Auto-generated warning chime
├── models/                 # Pretrained model weights (downloaded on first run)
├── data/doomscroll.db      # Local SQLite database (auto-created)
├── requirements.txt        # Dependencies
└── .streamlit/config.toml  # Dark theme config -->
```
