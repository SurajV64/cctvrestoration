# CCTV Restoration Backend - Complete Documentation

## 📋 Table of Contents
1. [Overview](#overview)
2. [Programming Languages](#programming-languages)
3. [Core Technologies & Frameworks](#core-technologies--frameworks)
4. [Libraries & Dependencies](#libraries--dependencies)
5. [Backend Architecture](#backend-architecture)
6. [Workflow & Request Processing](#workflow--request-processing)
7. [Database Schema](#database-schema)
8. [AI/ML Models & Computer Vision](#aiml-models--computer-vision)
9. [Image/Video Processing Pipeline](#imagevideo-processing-pipeline)
10. [API Endpoints](#api-endpoints)

---

## 🎯 Overview

This is a **CCTV Restoration System** backend that provides:
- **Image Restoration**: Enhances blurry/low-quality CCTV images using AI models
- **Video Restoration**: Processes video frames to restore quality
- **Colorization**: Converts grayscale images to color
- **Face Recognition**: Identifies criminals from restored images/videos
- **Criminal Database Management**: CRUD operations for criminal records

---

## 💻 Programming Languages

### Primary Language
- **Python 3.x** - Main backend language

### Why Python?
- Excellent libraries for computer vision (OpenCV)
- Strong ML/AI ecosystem (scikit-learn, GFPGAN, Real-ESRGAN)
- Easy integration with deep learning frameworks
- Flask for web framework

---

## 🛠️ Core Technologies & Frameworks

### 1. **Flask** (Web Framework)
- **Version**: Latest
- **Purpose**: HTTP server, routing, request handling, session management
- **Key Features Used**:
  - Route decorators (`@app.route`)
  - Request/Response handling
  - Session management for admin authentication
  - Template rendering (Jinja2)
  - File upload handling (`werkzeug.utils.secure_filename`)

### 2. **SQLite3** (Database)
- **Purpose**: Lightweight relational database
- **Storage**: `database.db` file
- **Usage**: Criminal records, user data storage

### 3. **OpenCV (cv2)** (Computer Vision)
- **Purpose**: Image/video processing, face detection
- **Key Operations**:
  - Image reading/writing
  - Video capture and processing
  - Face detection using Haar Cascades
  - Color space conversions (BGR, RGB, LAB, YUV)
  - Image filtering and enhancement
  - Video encoding/decoding

---

## 📚 Libraries & Dependencies

### AI/ML Libraries
1. **GFPGAN** (`gfpgan`)
   - Face restoration and enhancement
   - Model: `GFPGANv1.4.pth`
   - Architecture: Clean architecture with channel multiplier 2

2. **Real-ESRGAN** (`realesrgan`)
   - Background and general image upscaling
   - Model: `RealESRGAN_x2plus.pth`
   - Architecture: RRDBNet (23 blocks, 64 features, 32 grow channels)

3. **BasicSR** (`basicsr`)
   - Provides RRDBNet architecture for Real-ESRGAN

4. **scikit-learn** (`sklearn`)
   - **KNeighborsClassifier**: Face recognition model
   - Used for criminal identification

5. **joblib**
   - Model serialization/deserialization
   - Saves/loads trained face recognition model (`face_recognition_model.pkl`)

### Image Processing Libraries
6. **NumPy** (`numpy`)
   - Array operations, mathematical computations
   - Image data manipulation

7. **scikit-image** (`skimage`)
   - `exposure.adjust_gamma()`: Gamma correction
   - `metrics.peak_signal_noise_ratio`: PSNR calculation
   - `metrics.structural_similarity`: SSIM calculation

8. **Matplotlib** (`matplotlib.pyplot`)
   - Image visualization and comparison plots

### Utility Libraries
9. **tqdm**
   - Progress bars for video processing

10. **pandas** (`pd`)
    - Data manipulation (though minimal usage in current code)

11. **datetime**
    - Date/time operations

12. **serial** (imported but not actively used)
    - Potential hardware integration

---

## 🏗️ Backend Architecture

### Architecture Pattern
- **MVC-like Pattern** (Model-View-Controller)
  - **Model**: SQLite database, file system storage
  - **View**: HTML templates (Jinja2)
  - **Controller**: Flask route handlers

### Application Structure
```
app.py (Main Application)
├── Flask App Initialization
├── Global Model Loading (GFPGAN, Real-ESRGAN)
├── Database Connection Functions
├── Image/Video Processing Functions
├── Face Recognition Functions
└── Route Handlers (API Endpoints)
```

### Key Components

#### 1. **Model Initialization** (Global)
- Loaded at application startup:
  - `bg_model`: Real-ESRGAN background upsampler
  - `bg_upsampler`: RealESRGANer instance
  - `gfpganer`: GFPGAN face restorer
  - `face_detector`: Haar Cascade face detector

#### 2. **Database Layer**
- SQLite connection management
- CRUD operations for criminals table

#### 3. **Processing Layer**
- Image enhancement functions
- Video frame processing
- Face detection and recognition

---

## 🔄 Workflow & Request Processing

### General Request Flow

```
Client Request
    ↓
Flask Route Handler
    ↓
Request Validation
    ↓
File Upload (if applicable)
    ↓
Processing Function
    ├── Image/Video Processing
    ├── AI Model Inference
    └── Quality Enhancement
    ↓
Database Operations (if needed)
    ↓
Response (Template/Redirect)
```

### Detailed Workflows

#### **1. Image Restoration Workflow** (`/cctv` route)

```
POST Request with Image File
    ↓
Save file to static/uploads/
    ↓
Read image using cv2.imread()
    ↓
GFPGAN Enhancement
    ├── Detect faces
    ├── Restore faces
    └── Upscale background (Real-ESRGAN)
    ↓
Quality Enhancement
    ├── Sharpening
    ├── Denoising
    ├── Histogram Equalization
    └── Gamma Correction
    ↓
Save to static/restored_final.png
    ↓
Face Recognition (if admin logged in)
    ├── Detect faces in restored image
    ├── Identify using KNN model
    └── Display identification
    ↓
Render upload.html template
```

#### **2. Video Restoration Workflow** (`/cctv1` route)

```
POST Request with Video File
    ↓
Save video to static/uploads/
    ↓
Initialize Video Processing
    ├── Open video with cv2.VideoCapture()
    ├── Get FPS, dimensions, frame count
    └── Create VideoWriter for output
    ↓
For Each Frame:
    ├── Read frame
    ├── GFPGAN + Real-ESRGAN enhancement
    ├── Quality enhancement
    ├── Calculate PSNR/SSIM metrics
    └── Write to output video
    ↓
Release resources
    ↓
Face Recognition on restored video (if admin)
    ↓
Render uploadvid.html template
```

#### **3. Grayscale Colorization Workflow** (`/recolor` route)

```
POST Request with Grayscale Image
    ↓
Save file to static/uploads/
    ↓
Load Caffe Model
    ├── colorization_deploy_v2.prototxt
    ├── colorization_release_v2.caffemodel
    └── pts_in_hull.npy (color points)
    ↓
Image Preprocessing
    ├── Convert to LAB color space
    ├── Extract L channel
    └── Resize to 224x224
    ↓
Neural Network Inference
    ├── Forward pass through Caffe model
    └── Get AB color channels
    ↓
Post-processing
    ├── Resize AB channels to original size
    ├── Combine L + AB channels
    └── Convert LAB to BGR
    ↓
Save to static/colored.jpg
    ↓
Render uploadgray.html template
```

#### **4. Criminal Registration Workflow** (`/add` route)

```
POST Request with Criminal Data
    ↓
Extract form data (name, phone, email, etc.)
    ↓
Create face image folder: static/faces/{name}_{phone}/
    ↓
Webcam Capture Loop
    ├── Capture frames from camera (cv2.VideoCapture(0))
    ├── Detect faces using Haar Cascade
    ├── Save face crops every 10 frames
    └── Capture 50 face images total
    ↓
Train Face Recognition Model
    ├── Load all face images from static/faces/
    ├── Resize to 50x50
    ├── Flatten to feature vectors
    ├── Train KNeighborsClassifier (K=5)
    └── Save model to static/face_recognition_model.pkl
    ↓
Insert Criminal Record to Database
    ↓
Redirect to registration page
```

#### **5. Face Recognition Workflow** (`affender()` / `affender1()`)

```
Load Restored Image/Video
    ↓
For Each Frame (or single image):
    ├── Convert to grayscale
    ├── Detect faces using Haar Cascade
    ├── Extract face region
    ├── Resize to 50x50
    ├── Flatten to feature vector
    ├── Predict using KNN model
    └── Display name on image
    ↓
Return identified person name
```

---

## 🗄️ Database Schema

### Database: `database.db` (SQLite)

### Table: `criminals`

```sql
CREATE TABLE criminals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    phone INTEGER,
    email TEXT NOT NULL,
    address TEXT NOT NULL,
    gender TEXT NOT NULL,
    age INTEGER,
    crime TEXT NOT NULL
)
```

### Database Operations

1. **Create**: `INSERT INTO criminals (...)`
2. **Read**: `SELECT * FROM criminals` or `SELECT * FROM criminals WHERE id=?`
3. **Update**: `UPDATE criminals SET ... WHERE id=?`
4. **Delete**: `DELETE FROM criminals WHERE id=?`
5. **Count**: `SELECT COUNT(*) FROM criminals`

### File System Storage

- **Uploaded Files**: `static/uploads/`
- **Restored Images**: `static/restored_final.png`, `static/colored.jpg`
- **Restored Videos**: `static/restored_video.mp4`
- **Face Images**: `static/faces/{name}_{phone}/`
- **Trained Models**: `static/face_recognition_model.pkl`

---

## 🤖 AI/ML Models & Computer Vision

### 1. **GFPGAN (Generative Facial Prior GAN)**
- **Purpose**: Face restoration and enhancement
- **Model File**: `GFPGANv1.4.pth`
- **Architecture**: Clean architecture
- **Upscale Factor**: 2x
- **Channel Multiplier**: 2
- **Input**: BGR image (uint8)
- **Output**: Restored image with enhanced faces

### 2. **Real-ESRGAN (Real-Enhanced Super-Resolution GAN)**
- **Purpose**: General image upscaling and background enhancement
- **Model File**: `RealESRGAN_x2plus.pth`
- **Architecture**: RRDBNet
  - Input channels: 3
  - Output channels: 3
  - Feature channels: 64
  - Blocks: 23
  - Growth channels: 32
  - Scale: 2x
- **Integration**: Used as background upsampler for GFPGAN

### 3. **Caffe Colorization Model**
- **Purpose**: Grayscale to color conversion
- **Files**:
  - `colorization_deploy_v2.prototxt` (network definition)
  - `colorization_release_v2.caffemodel` (weights)
  - `pts_in_hull.npy` (color quantization points)
- **Input**: Grayscale image (L channel in LAB space)
- **Output**: Colorized image (AB channels predicted)

### 4. **Haar Cascade Face Detector**
- **Purpose**: Face detection
- **File**: `haarcascade_frontalface_default.xml`
- **Algorithm**: Viola-Jones algorithm
- **Usage**: 
  - Criminal registration (capture faces)
  - Face recognition (detect faces before identification)

### 5. **K-Nearest Neighbors (KNN) Classifier**
- **Purpose**: Face recognition/identification
- **Algorithm**: KNeighborsClassifier (K=5)
- **Training Data**: Face images from `static/faces/` folders
- **Feature Extraction**: 
  - Resize face to 50x50
  - Flatten to 7500-dimensional vector (50×50×3)
- **Model Storage**: `static/face_recognition_model.pkl` (joblib)

---

## 🎬 Image/Video Processing Pipeline

### Image Enhancement Pipeline

```
Input Image (BGR, uint8)
    ↓
[Optional] Type Conversion
    ↓
1. Sharpening Filter
   └── Kernel: [[0,-1,0], [-1,5,-1], [0,-1,0]]
    ↓
2. Bilateral Filter (Denoising)
   └── Preserves edges while removing noise
    ↓
3. Histogram Equalization
   └── YUV color space → Equalize Y channel
    ↓
4. Gamma Correction
   └── exposure.adjust_gamma(gamma=0.9 for images, 0.95 for videos)
    ↓
Output Enhanced Image (BGR, uint8)
```

### Video Processing Pipeline

```
Input Video File
    ↓
Open with cv2.VideoCapture()
    ↓
Extract Metadata:
    ├── FPS
    ├── Width × Height
    └── Total Frame Count
    ↓
Create VideoWriter (mp4v codec)
    ↓
For Each Frame:
    ├── Read frame
    ├── GFPGAN Enhancement
    │   ├── Face detection
    │   ├── Face restoration
    │   └── Background upscaling (Real-ESRGAN)
    ├── Quality Enhancement
    │   ├── Sharpening
    │   ├── Denoising
    │   ├── Histogram Equalization
    │   └── Gamma Correction
    ├── Resize (if not upscaled)
    ├── Calculate Metrics (PSNR, SSIM)
    └── Write to output video
    ↓
Release Resources
    ↓
Output Restored Video
```

### Colorization Pipeline

```
Grayscale Input Image
    ↓
Load Caffe Model & Color Points
    ↓
Preprocessing:
    ├── Scale to [0,1] (float32)
    ├── Convert BGR → LAB
    ├── Resize to 224×224
    ├── Extract L channel
    └── Subtract 50 (normalization)
    ↓
Neural Network Forward Pass
    └── Predict AB color channels
    ↓
Post-processing:
    ├── Resize AB to original dimensions
    ├── Combine L + AB channels
    ├── Convert LAB → BGR
    ├── Clip to [0,1]
    └── Convert to uint8 [0,255]
    ↓
Colorized Output Image
```

---

## 🌐 API Endpoints

### Authentication & Navigation

| Route | Methods | Description |
|-------|---------|-------------|
| `/` | GET, POST | Home/login page |
| `/login` | GET, POST | Admin login |
| `/logout` | GET | Admin logout |
| `/about` | GET | About page |
| `/contact` | GET | Contact page |
| `/dashboard` | GET | Admin dashboard (shows criminal count) |

### Image/Video Processing

| Route | Methods | Description |
|-------|---------|-------------|
| `/cctv` | GET, POST | Image restoration (GFPGAN + Real-ESRGAN) |
| `/cctv1` | GET, POST | Video restoration (frame-by-frame processing) |
| `/recolor` | GET, POST | Grayscale image colorization |

### Criminal Management

| Route | Methods | Description |
|-------|---------|-------------|
| `/criminals` | GET | List all criminals |
| `/add` | GET, POST | Register new criminal (with face capture) |
| `/edit/<id>` | GET, POST | Edit criminal record |
| `/delete/<id>` | GET | Delete criminal record |
| `/result` | GET | Face recognition result page |

---

## 🔐 Security & Session Management

### Session Management
- **Secret Key**: `'1a2b3c4d5e'` (hardcoded - should be environment variable)
- **Session Variable**: `session['admin_id']` for admin authentication
- **Default Credentials**: `admin/admin` (hardcoded - should use database)

### File Upload Security
- Uses `werkzeug.utils.secure_filename()` to sanitize filenames
- Files saved to `static/uploads/` directory

---

## 📊 Performance Metrics

### Quality Metrics Calculated
1. **PSNR (Peak Signal-to-Noise Ratio)**
   - Measures image quality
   - Higher = better quality
   - Calculated per frame for videos

2. **SSIM (Structural Similarity Index)**
   - Measures structural similarity
   - Range: 0-1 (1 = identical)
   - Calculated per frame for videos

### Processing Configuration
- **Upscale Factor**: 2x (configurable)
- **Frame Skip**: 1 (process all frames, configurable)
- **GPU Support**: Enabled (USE_GPU = True)
- **Progress Tracking**: tqdm progress bars

---

## 🚀 Deployment Considerations

### Model Files Required
- `GFPGANv1.4.pth` (~348 MB)
- `RealESRGAN_x2plus.pth` (~67 MB)
- `colorization_release_v2.caffemodel` (~229 MB)
- `colorization_deploy_v2.prototxt`
- `pts_in_hull.npy`
- `haarcascade_frontalface_default.xml`
- `gfpgan/weights/` directory with:
  - `detection_Resnet50_Final.pth`
  - `parsing_parsenet.pth`

### System Requirements
- **Python**: 3.7+
- **RAM**: Minimum 8GB (recommended 16GB+ for video processing)
- **GPU**: Optional but recommended (CUDA-compatible)
- **Storage**: ~1GB+ for models and processed files

### Environment Setup
```bash
pip install flask opencv-python numpy scikit-learn scikit-image
pip install gfpgan realesrgan basicsr
pip install joblib pandas matplotlib tqdm
```

---

## 🔧 Key Functions Reference

### Image Processing Functions
- `enhance_quality(img)`: General image enhancement
- `enhance_qualityvid(img)`: Video frame enhancement
- `recolor(fname)`: Grayscale colorization

### Face Recognition Functions
- `extract_faces(img)`: Detect faces in image
- `identify_face(facearray)`: Identify person from face
- `train_model()`: Train KNN classifier on face database
- `affender()`: Face recognition on video
- `affender1()`: Face recognition on image

### Database Functions
- `get_db()`: Get SQLite database connection

---

## 📝 Notes & Limitations

### Current Limitations
1. **Hardcoded Credentials**: Admin login uses hardcoded username/password
2. **Session Security**: Secret key is hardcoded
3. **No Error Handling**: Limited error handling in some routes
4. **Synchronous Processing**: Video processing blocks request thread
5. **No Queue System**: Large videos may timeout
6. **File Management**: No cleanup of old uploaded/processed files

### Potential Improvements
1. Use environment variables for secrets
2. Implement async processing for videos
3. Add Redis/celery for background tasks
4. Implement proper authentication (JWT, OAuth)
5. Add file size limits and validation
6. Implement caching for model loading
7. Add logging and monitoring
8. Database connection pooling

---

## 📚 Additional Resources

### Model Sources
- **GFPGAN**: https://github.com/TencentARC/GFPGAN
- **Real-ESRGAN**: https://github.com/xinntao/Real-ESRGAN
- **Caffe Colorization**: http://richzhang.github.io/colorization/

### Documentation
- Flask: https://flask.palletsprojects.com/
- OpenCV: https://docs.opencv.org/
- scikit-learn: https://scikit-learn.org/

---

**Last Updated**: Based on current codebase analysis
**Version**: 1.0

