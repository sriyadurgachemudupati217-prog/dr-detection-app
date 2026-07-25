# Diabetic Retinopathy Detection

A deep learning-based web application for detecting the severity of Diabetic Retinopathy from retinal fundus images using transfer learning with EfficientNetB0.

## Features

- Upload retinal fundus images
- Image preprocessing and validation
- EfficientNetB0-based transfer learning model
- Predicts one of five diabetic retinopathy stages
- Confidence score for predictions
- Flask web application
- Modular project architecture

## Tech Stack

- Python
- Flask
- TensorFlow / Keras
- EfficientNetB0
- Pillow
- NumPy
- HTML
- CSS
- JavaScript

## Project Structure

```
dr-detection-app/
│
├── app/
│   ├── model/
│   ├── utils/
│   ├── static/
│   ├── templates/
│   ├── config.py
│   └── routes.py
│
├── training/
├── models/
├── tests/
├── requirements.txt
└── run.py
```

## Model

- EfficientNetB0 (ImageNet pretrained)
- Transfer Learning
- Five output classes:
  - No DR
  - Mild
  - Moderate
  - Severe
  - Proliferative DR

## Installation

Clone the repository

```bash
git clone https://github.com/sriyadurgachemudupati217-prog/dr-detection-app.git
```

Go into the project

```bash
cd dr-detection-app
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python run.py
```

The application will start at

```
http://127.0.0.1:5000
```

## Future Improvements

- Complete prediction API
- Interactive frontend
- Model evaluation dashboard
- Deployment using Docker
- Cloud deployment

## Author

Sriya Durga Chemudupati