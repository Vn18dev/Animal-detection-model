
# Animal Detection and Classification System 🐾

An AI-powered animal detection and classification system capable of identifying multiple animal species in images and videos using deep learning and computer vision. The system detects animals, classifies them according to their species, highlights carnivorous animals with **red bounding boxes**, and displays popup alerts indicating the number of carnivores detected.

---

## 📌 Project Overview

The **Animal Detection and Classification System** uses a custom-trained YOLO (You Only Look Once) object detection model to identify and classify different animal species in images and videos.

The application provides an interactive Graphical User Interface (GUI) supporting both image and video input. Detected animals are highlighted with bounding boxes, species labels, and confidence scores.

The system also incorporates a dietary classification mechanism that categorizes detected animals into three groups:

- Carnivores
- Herbivores
- Omnivores

Whenever carnivorous animals are detected, the system highlights them using red bounding boxes and generates a popup notification displaying the total number of carnivores identified.

### 🎯 Project Objectives

- Develop and train a custom machine learning model for animal detection.
- Identify multiple animals within a single image or video frame.
- Distinguish between different animal species.
- Classify detected animals into dietary categories.
- Highlight carnivorous animals using red bounding boxes.
- Display the number of detected carnivorous animals through popup notifications.
- Develop an interactive GUI supporting image and video processing.
- Display processed images and videos with detection results.

---

## ✨ Key Features

### 1. Multi-Animal Detection
- Detect multiple animals simultaneously within a single frame.
- Identify different animal species.
- Display bounding boxes around detected animals.
- Show species names and confidence scores.

### 2. Animal Classification

Detected animals are categorized into three dietary groups:

| Category | Examples | Bounding Box Color |
|---|---|---|
| Carnivores | Lion, Tiger, Wolf, Leopard | 🔴 Red |
| Herbivores | Elephant, Deer, Zebra, Giraffe | 🟢 Green |
| Omnivores | Pig, Monkey, Bear | 🟡 Yellow |

*Dietary classifications are configurable through the animal classification database.*

### 3. Carnivore Detection and Alert System
- Automatically identify detected carnivorous species.
- Highlight carnivores using red bounding boxes.
- Count the total number of carnivores detected.
- Display popup notifications when carnivores are identified.
- Update detection statistics during video processing.

### 4. Image Detection
- Upload images in JPG, JPEG, and PNG formats.
- Process uploaded images using the trained YOLO model.
- Display annotated images after detection.
- Show animal names, confidence scores, and detection counts.

### 5. Video Detection
- Upload videos in MP4, AVI, and MOV formats.
- Perform frame-by-frame animal detection.
- Display annotated video previews.
- Track the number of detected animals and carnivores.
- Generate downloadable processed videos.

### 6. Interactive GUI Dashboard
- Simple and user-friendly interface.
- Separate image and video detection sections.
- Detection statistics dashboard.
- Annotated media preview.
- Carnivore alert notifications.

---

## 🛠️ Technology Stack

| Technology | Application |
|---|---|
| Python | Core Programming Language |
| YOLO11 | Object Detection |
| PyTorch | Deep Learning Framework |
| OpenCV | Image and Video Processing |
| Streamlit | Graphical User Interface |
| NumPy | Numerical Operations |
| Pandas | Data Handling |
| Matplotlib | Data Visualization |
| YAML | Model Configuration |
| Git & GitHub | Version Control |

---

## 🏗️ System Architecture

```text
                 INPUT MEDIA
                      |
             +--------+--------+
             |                 |
           IMAGE             VIDEO
             |                 |
             +--------+--------+
                      |
               YOLO DETECTION
                      |
             SPECIES IDENTIFICATION
                      |
             DIETARY CLASSIFICATION
                      |
          +-----------+-----------+
          |           |           |
       CARNIVORE   HERBIVORE   OMNIVORE
          |           |           |
         RED        GREEN       YELLOW
       BOUNDING    BOUNDING    BOUNDING
         BOX         BOX         BOX
          |
     CARNIVORE COUNTER
          |
    POPUP NOTIFICATION
          |
     ANNOTATED OUTPUT
          |
       GUI PREVIEW
```

---

## 📂 Project Directory Structure

```text
Animal-Detection-System/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── config/
│   ├── config.yaml
│   └── animal_classes.yaml
│
├── dataset/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── labels/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── data.yaml
│
├── models/
│   ├── pretrained/
│   ├── trained/
│   │   └── best.pt
│   └── checkpoints/
│
├── training/
│   ├── train.py
│   ├── validate.py
│   ├── evaluate.py
│   └── data_preprocessing.py
│
├── detection/
│   ├── detector.py
│   ├── image_detection.py
│   ├── video_detection.py
│   ├── animal_classifier.py
│   └── carnivore_detector.py
│
├── gui/
│   ├── app.py
│   ├── image_ui.py
│   ├── video_ui.py
│   ├── components.py
│   └── styles.py
│
├── utils/
│   ├── image_utils.py
│   ├── video_utils.py
│   ├── bounding_boxes.py
│   ├── animal_database.py
│   └── notifications.py
│
├── outputs/
│   ├── images/
│   ├── videos/
│   └── reports/
│
├── tests/
│   ├── test_detection.py
│   ├── test_classifier.py
│   └── test_video.py
│
└── assets/
    ├── icons/
    ├── screenshots/
    └── logo.png
```

---

## ⚙️ Installation and Setup

### Prerequisites

Ensure that the following software is installed:

- Python 3.10 or later
- pip package manager
- Git
- VS Code or any Python-compatible IDE

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Animal-Detection-System.git

cd Animal-Detection-System
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure the Model

Configure model parameters and animal categories using the YAML files inside the `config/` directory.

Ensure that the trained model weights are available at:

```text
models/trained/best.pt
```

### Step 5: Run the Application

```bash
streamlit run streamlit_app.py
```

The application will launch in your default browser.

### Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Create a new app in [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select the repository and branch, and set the main file path to `streamlit_app.py`.
4. Confirm that the model weights are available in the repository. The app prefers
   `models/trained/best.pt` and otherwise uses the included `yolov8n.pt` fallback.

Community Cloud installs the Python dependencies from `requirements.txt`.

---

## 🧠 Model Training

The system uses a YOLO-based object detection architecture trained on an animal image dataset.

### Training Workflow

1. Collect images containing different animal species.
2. Annotate animal locations using bounding boxes.
3. Prepare the dataset in YOLO annotation format.
4. Divide the dataset into training, validation, and testing sets.
5. Configure the dataset using `dataset/data.yaml`.
6. Train the model using the training script.
7. Evaluate model performance.
8. Save the trained weights in the `models/trained/` directory.

### Dataset Configuration Example

```yaml
path: ./dataset

train: images/train
val: images/val
test: images/test

names:
  0: lion
  1: tiger
  2: elephant
  3: deer
  4: zebra
  5: leopard
  6: wolf
  7: giraffe
```

### Model Training Command

```bash
yolo detect train model=yolo11n.pt data=dataset/data.yaml epochs=100 imgsz=640
```

The trained model weights can typically be found at:

```text
runs/detect/train/weights/best.pt
```

Copy the best-performing weights into:

```text
models/trained/best.pt
```

---

## 📊 Detection Output

The system generates the following information after processing an image or video:

| Parameter | Description |
|---|---|
| Animal Name | Identified species |
| Confidence Score | Detection confidence |
| Bounding Box | Location of detected animal |
| Dietary Category | Carnivore, herbivore, or omnivore |
| Total Animals | Total detected instances |
| Carnivore Count | Total detected carnivore instances |

### Example Output

```text
========== DETECTION RESULTS ==========

Total Animals Detected : 8

Species Identified:
Lion       : 2
Elephant   : 3
Deer       : 2
Zebra      : 1

Carnivores Detected    : 2
Herbivores Detected    : 6
Omnivores Detected     : 0

ALERT: 2 CARNIVOROUS ANIMALS DETECTED!

=======================================
```

*Note: The above is an illustrative output and not an actual model evaluation result.*

---

## 📈 Model Evaluation

The model's performance can be evaluated using the following metrics:

- **Precision:** Measures how many predicted animal detections are correct.
- **Recall:** Measures how many actual animals are successfully detected.
- **mAP@50:** Measures detection performance at an IoU threshold of 0.50.
- **mAP@50-95:** Measures detection performance across multiple IoU thresholds.
- **Inference Time:** Measures the time required to process an image or video frame.

Actual performance metrics will be added after model training and evaluation.

---

## 🔮 Future Enhancements

- Real-time animal detection through webcam and CCTV feeds.
- Integration with animal tracking algorithms.
- Wildlife monitoring and conservation applications.
- Detection of rare and endangered animal species.
- Geographical identification and location-based animal monitoring.
- Improved species classification using larger custom datasets.
- Export detection reports in PDF and CSV formats.
- Deployment through a cloud-based web application.
- Mobile application integration.

---

## 🚀 Applications

- Wildlife monitoring and conservation.
- Forest surveillance systems.
- Animal behavior observation.
- Zoo monitoring and management.
- Wildlife photography analysis.
- Educational and research applications.
- Automated animal identification systems.

---

## 📜 License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## 👨‍💻 Project Information

**Project Name:** Animal Detection and Classification System

**Domain:** Machine Learning | Deep Learning | Computer Vision

**Primary Framework:** YOLO + PyTorch

**Programming Language:** Python

**Interface:** Streamlit GUI

**Repository:** https://github.com/Vn18dev/Animal-detection-model

--- 

## 👨‍💻 Author

**Vaibhav Nikam**

Electronics and Telecommunication Engineering Student

GitHub: [VN-18](https://github.com/Vn18dev)

---

## 🙏 Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) - YOLO object detection.
- [OpenCV](https://opencv.org/) - Computer vision tools.
- [PyTorch](https://pytorch.org/) - Deep learning framework.
- [Streamlit](https://streamlit.io/) - GUI development.
- [Roboflow](https://roboflow.com/) - Dataset annotation and preparation.

---

⭐ If you find this project useful, consider giving the repository a star!

**Building intelligent systems for smarter wildlife detection and monitoring.** 🐾


