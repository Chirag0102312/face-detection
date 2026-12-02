[Face_Detection_README.md](https://github.com/user-attachments/files/35734529/Face_Detection_README.md)
# Real-Time Face Detection using OpenCV DNN

![Python](https://img.shields.io/badge/Python-3.x-3776AB) ![OpenCV](https://img.shields.io/badge/OpenCV-DNN-5C3EE8) ![Computer Vision](https://img.shields.io/badge/Computer%20Vision-SSD-167D7F)

A Python computer vision project that detects human faces in a live webcam feed using OpenCV's Deep Neural Network (DNN) module and a pretrained Caffe SSD face detector. Detected faces are highlighted with bounding boxes and confidence scores in real time.

## Features

- Live webcam input via `cv2.VideoCapture(0)`.
- Pretrained SSD face detection using OpenCV DNN.
- 300 × 300 input preprocessing and a confidence threshold of 0.5.
- Green bounding boxes and percentage confidence labels.
- Press **Q** to exit and release the webcam.

## Technology stack

Python, OpenCV, Caffe model format, SSD (Single Shot Detector), computer vision.

## How it works

1. Load the pretrained network architecture and weights.
2. Capture a video frame, resize it to 300 × 300 and construct an input blob with mean subtraction.
3. Run a forward pass through the network.
4. Filter detections above 50% confidence and scale bounding boxes to the original frame dimensions.
5. Display annotated frames until the user presses Q.

## Setup and usage

Install Python 3 and ensure that a webcam is connected. Open a terminal inside the repository folder.

```bash
python -m pip install -r requirements.txt
```

Download these two pretrained model files from OpenCV and place them beside `face_detection.py` with the exact filenames below. They are external dependencies, not models trained for this project. They are intentionally excluded from this repository; you may also use the matching files from the original local project.

- [deploy.prototxt](https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt)
- [res10_300x300_ssd_iter_140000.caffemodel](https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel)

On Windows PowerShell, you can also download them with:

```powershell
Invoke-WebRequest 'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt' -OutFile deploy.prototxt
Invoke-WebRequest 'https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel' -OutFile res10_300x300_ssd_iter_140000.caffemodel
```

Run:

```bash
python face_detection.py
```

If the webcam does not open, check camera permissions, close other camera applications and confirm the correct camera index. Use a desktop environment with GUI support.

## Project structure

```text
face-detection/
├── face_detection.py
├── requirements.txt
├── README.md
└── .gitignore
```

The two model files are added locally during setup.

## Limitations and future improvements

This detects faces; it does not recognize identities or train a new model. Detection quality depends on lighting, pose, occlusion and camera quality. Confidence scores are not measured accuracy. Future work could add image/video file input, configurable thresholds and benchmark evaluation.

## Acknowledgements

Pretrained network and model resources: [OpenCV](https://github.com/opencv/opencv) and [OpenCV third-party resources](https://github.com/opencv/opencv_3rdparty). Refer to upstream terms before redistributing model files.
