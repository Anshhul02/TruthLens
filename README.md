# TruthLens
### A Lightweight Multimodal Framework for Fake News Video Detection

TruthLens is a research prototype that analyzes English-language news videos and their spoken content using a multimodal machine-learning pipeline. It combines visual features extracted from video frames with speech-derived text features to produce a **REAL** or **FAKE** classification, alongside supporting explainability information.

The project also provides a separate text-based detection workflow, user authentication, an administrative interface, and a FastAPI backend with a React frontend.

> **Research limitation:** TruthLens is an experimental classifier, not a universal fact-checking system. Its predictions should be interpreted as model outputs for content similar to the data and conditions used during development and evaluation. It does not establish whether every statement in a video is factually true, and it is not designed to detect misleading dates, captions, event context, or every possible form of misinformation.

---

## Contents

- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [System Architecture](#system-architecture)
- [Application Screenshots](#application-screenshots)
- [Technology Stack](#technology-stack)
- [Research Dataset and Evaluation](#research-dataset-and-evaluation)
- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Application](#running-the-application)
- [API Endpoints](#api-endpoints)
- [Explainability](#explainability)
- [Limitations](#limitations)
- [Responsible Use](#responsible-use)
- [Future Work](#future-work)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Key Features

- **Multimodal video analysis:** combines visual information from sampled video frames with text transcribed from the audio.
- **Visual feature extraction:** uses ResNet50 to generate frame-level visual representations.
- **Speech transcription:** uses Whisper to convert spoken audio into text.
- **Text representation:** uses BERT to extract contextual text features.
- **Feature fusion and classification:** combines visual and text representations and passes the fused representation to an XGBoost classifier.
- **Text-only analysis:** provides a separate workflow for analyzing supplied news text using BERT and a dedicated XGBoost model.
- **Explainability support:** integrates Grad-CAM visual explanations and SHAP-based feature analysis.
- **Web application:** provides a React user interface for video upload, text analysis, and result viewing.
- **Backend API:** uses FastAPI for prediction, authentication, and administrative workflows.
- **User and admin functionality:** includes registration/login and administrative pages.
- **Database integration:** uses MongoDB through Motor/PyMongo.

## How It Works

### 1. Multimodal video detection

The video workflow follows these stages:

1. **Video input:** the user uploads a supported video file through the web interface.
2. **Frame sampling:** eight frames are sampled for visual analysis.
3. **Visual feature extraction:** ResNet50 extracts a 2,048-dimensional representation from each selected frame; the project's fusion workflow uses the visual representation prepared for classification.
4. **Audio transcription:** Whisper transcribes the video's spoken audio.
5. **Text feature extraction:** BERT converts the transcript into a 768-dimensional contextual representation.
6. **Feature fusion:** the visual and text representations are combined into a 2,816-dimensional fused feature vector.
7. **Classification:** the fused features are evaluated by the trained XGBoost model.
8. **Result presentation:** the application displays the predicted class, prediction probability, and available supporting explainability information.

```text
                    Uploaded News Video
                            |
                +-----------+-----------+
                |                       |
           Video Frames              Audio Track
                |                       |
             8 Frames                 Whisper
                |                       |
             ResNet50               Transcript
                |                       |
        Visual Features                 BERT
          2048 features            768 features
                |                       |
                +-----------+-----------+
                            |
                       Feature Fusion
                       2816 features
                            |
                         XGBoost
                            |
                    REAL / FAKE Result
                            |
                 Explainability Evidence
                  Grad-CAM + SHAP
```

*The diagram describes the intended processing flow; implementation details such as preprocessing and feature aggregation are defined in the source code.*

### 2. Text-only detection

The separate text workflow accepts news text directly, without requiring a video:

```text
             User-provided News Text
                       |
                      BERT
                       |
              Text Representation
                       |
              Text XGBoost Model
                       |
                REAL / FAKE Result
```

The text-only classifier is separate from the multimodal video classifier and uses its own decision threshold.

## System Architecture

| Layer | Main components | Responsibility |
|---|---|---|
| Frontend | React, Vite, CSS | User interface, authentication screens, video upload, text input, result presentation, admin pages |
| Backend | FastAPI | API routes, request handling, authentication, prediction orchestration |
| Visual processing | OpenCV, ResNet50, PyTorch | Video frame processing and visual feature extraction |
| Audio processing | Whisper, FFmpeg | Audio transcription |
| Text processing | BERT, Transformers | Contextual text feature extraction |
| Classification | XGBoost | Multimodal and text-only classification |
| Explainability | Grad-CAM, SHAP | Visual and feature-level explanations |
| Database | MongoDB, Motor, PyMongo | Application data and user/admin workflows |

## Application Screenshots

The following screenshots are stored in `assets/screenshots/`. Add the screenshot package contents to that path in the repository.

### User Login

![TruthLens user login screen](assets/screenshots/01-login.png)

### Video Detection

![TruthLens video upload interface](assets/screenshots/02-video-upload.png)

### Text-Based Detection

![TruthLens text analysis interface](assets/screenshots/03-text-detection.png)

### Detection Results

![TruthLens detection results](assets/screenshots/04-detection-results.png)

### Grad-CAM Explainability

![TruthLens Grad-CAM frame explanations](assets/screenshots/05-gradcam-explainability.png)

### Admin Login

![TruthLens admin login screen](assets/screenshots/06-admin-login.png)

### Admin Dashboard

![TruthLens admin dashboard screen](assets/screenshots/07-admin-dashboard.png)


## Technology Stack

**Frontend**
- React
- Vite
- JavaScript
- CSS
- Axios
- React Router
- Font Awesome

**Backend**
- Python
- FastAPI
- Uvicorn
- Pydantic
- MongoDB
- Motor and PyMongo
- Argon2 password hashing
- JSON Web Tokens

**Machine Learning and Processing**
- PyTorch
- Torchvision
- Transformers
- BERT
- Whisper
- ResNet50
- XGBoost
- SHAP
- OpenCV
- NumPy
- Pillow
- Grad-CAM

## Research Dataset and Evaluation

The development and evaluation work used the following dataset summaries:

### Multimodal video dataset

| Split | Number of samples |
|---|---:|
| Training | 213 |
| Validation | 46 |
| Test | 46 |
| **Total** | **305** |

Class distribution:
- REAL: 180
- FAKE: 125

The recorded multimodal test results at a **0.50 decision threshold** were:

| Metric | Result |
|---|---:|
| Accuracy | 82.61% |
| ROC-AUC | 0.961 |

The application currently uses a **0.30 threshold** for the multimodal interface. The figures above are reported at 0.50 and should not be interpreted as measurements at the application's 0.30 threshold.

### Text-only dataset

The text-only dataset summary contains 278 records:
- REAL: 160
- FAKE: 118

The text-only workflow currently uses a **0.39 decision threshold**.

These figures describe the project's recorded experimental setup. They do not guarantee equivalent performance on new sources, topics, languages, video formats, or manipulation techniques. The datasets and generated evaluation artifacts are not included in this repository.

## Repository Structure

```text
TruthLens/
├── Features/
│   └── feature_fusion.py
├── backend/
│   ├── controllers/
│   ├── models/
│   ├── routes/
│   ├── services/
│   ├── utils/
│   ├── config.py
│   ├── database.py
│   ├── main.py
│   └── requirements.txt
├── data_processing/
│   ├── audio_processor.py
│   └── video_processor.py
├── explainability/
│   └── gradcam.py
├── frontend/
│   ├── public/
│   ├── src/
│   ├── package.json
│   └── ...
├── models/
│   ├── text_xgboost_model.json
│   ├── xgboost_fusion_model.json
│   └── ...
├── assets/
│   └── screenshots/
├── .gitignore
├── package.json
├── package-lock.json
├── README.md
└── LICENSE
```

## Prerequisites

Install the following before setting up the project:

- Git
- Python (use a version compatible with the installed PyTorch, Torchvision, and other Python packages)
- Node.js and npm
- MongoDB (local instance or an accessible MongoDB deployment)
- FFmpeg, required by the audio transcription workflow
- Sufficient disk space for Python machine-learning dependencies and model downloads

PyTorch and Torchvision must be installed in compatible versions for the target operating system and hardware. GPU acceleration is optional and depends on a compatible CUDA environment.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Anshhul02/TruthLens.git
cd TruthLens
```

### 2. Create and activate a Python virtual environment

**Windows PowerShell**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install backend dependencies

From the repository root:

```bash
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

Install a PyTorch/Torchvision build compatible with your machine if the requirements installation does not provide the appropriate build. Install FFmpeg separately using the package manager or installer for your operating system, and ensure its executable is available on `PATH`.

### 4. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

## Configuration

Create the backend environment file:

```text
backend/.env
```

Set the configuration values required by `backend/config.py` and `backend/database.py`, including the appropriate MongoDB connection details and application authentication/security settings.

Do not commit `.env` files, database credentials, secret keys, access tokens, or other private configuration. The repository's `.gitignore` excludes the backend environment file.

Before running the application, confirm:
- MongoDB is running or the configured remote database is reachable.
- The environment variables expected by the backend are present.
- FFmpeg is installed and available on `PATH`.
- Any model assets or pretrained model weights required by the source code can be accessed or downloaded.

## Running the Application

Run the backend and frontend in separate terminals.

### Terminal 1 — Backend

From the repository root, with the Python virtual environment activated:

```bash
uvicorn backend.main:app --reload
```

The backend is expected to be available at:

- API base: `http://127.0.0.1:8000`
- Interactive API documentation: `http://127.0.0.1:8000/docs`

### Terminal 2 — Frontend

From the repository root:

```bash
cd frontend
npm run dev
```

Open the local URL printed by Vite in the terminal (commonly `http://localhost:5173`).

> **Note:** The frontend's API base URL and CORS settings must match the backend configuration. Check the frontend API configuration and backend CORS configuration if the interface loads but API requests fail.

## API Endpoints

The application includes the following prediction routes:

| Endpoint | Purpose |
|---|---|
| `POST /api/predictions/predict` | Submit a video for multimodal prediction |
| `POST /api/predictions/text-predict` | Submit news text for text-only prediction |

Authentication and administrative routes are also implemented under the backend routes/controllers. Refer to the route modules and the interactive API documentation at `/docs` for the current request schemas, authentication requirements, and complete route list.

## Explainability

TruthLens includes two explainability approaches:

- **Grad-CAM:** produces visual heatmaps and overlays to help inspect image regions that contributed to a visual model's activation for a selected target.
- **SHAP:** provides feature-contribution analysis for model predictions.

These methods help inspect model behavior; they do not prove that a prediction is correct or establish the factual authenticity of a video. Explanations should be interpreted alongside the model, input, and evaluation limitations.

## Limitations

- The system is a research prototype and should not be treated as an authoritative fact-checking service.
- The current project scope focuses on English-language video files and supplied news text.
- It does not comprehensively detect misleading captions, incorrect dates, missing context, or every type of false claim.
- Performance on unseen sources, topics, editing methods, and manipulation types requires further independent evaluation.
- Prediction probabilities and explainability visualizations are model outputs, not calibrated guarantees of truth.
- Runtime behavior depends on compatible Python/ML dependencies, model availability, FFmpeg, MongoDB, and correct environment configuration.
- Dataset files and generated experiment outputs are intentionally not distributed in this repository.

## Responsible Use

Use TruthLens as an experimental decision-support tool. Do not use a single model prediction as the sole basis for moderation, reputational decisions, publication, or claims about an individual. Verify important claims using reliable independent sources and human review. Respect privacy, copyright, and the terms of any media used for testing.

## Future Work

Potential research and engineering directions include:

- broader evaluation on videos from unseen sources and topics;
- more robust testing against different video editing and manipulation techniques;
- calibration and threshold analysis on independent validation data;
- expanded multilingual evaluation;
- improved evidence presentation and model monitoring;
- reproducible environment and model-version management.

## License

**Copyright © 2026 Anshul Bhatt. All Rights Reserved.**

TruthLens is a proprietary software project.

This repository is publicly available for viewing, personal evaluation, educational reference, and recruitment assessment.

You may not copy, modify, reproduce, redistribute, sublicense, or commercially exploit this project or its original source code without prior written permission from the copyright owner.

You may not claim this project or its original work as your own.

Third-party libraries, dependencies, and assets remain subject to their respective licenses.

For permissions, licensing enquiries, or other authorized use, please contact the copyright owner.

See the [LICENSE](LICENSE) file for the complete licensing terms.

## Acknowledgements

TruthLens uses open-source machine-learning and software libraries, including React, FastAPI, PyTorch, Torchvision, Hugging Face Transformers, Whisper, XGBoost, SHAP, OpenCV, and MongoDB drivers. Their respective authors and maintainers retain their rights; consult each project's license and usage terms before redistribution or commercial use.
