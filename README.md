# Motor Bearing Fault Diagnosis Using Deep Learning

An AI-powered motor bearing fault diagnosis system that uses vibration signals, Deep Learning, and Explainable AI to identify bearing conditions. The project compares Custom CNN and ResNet18 models and provides an interactive diagnosis interface using Gradio.

## Project Overview

Motor bearings are important components of industrial machines. Bearing faults can affect machine performance and lead to unexpected failures.

This project uses vibration signal data from the **Case Western Reserve University (CWRU) Bearing Dataset** to classify motor bearing conditions into four categories:

- Normal
- Ball Fault
- Inner Race Fault
- Outer Race Fault

The system converts vibration signals into spectrograms and uses deep learning models to identify fault patterns.

## Project Objectives

- Analyze motor bearing vibration signals.
- Preprocess raw `.mat` recordings.
- Generate spectrograms using Short-Time Fourier Transform (STFT).
- Develop and compare Custom CNN and ResNet18 models.
- Evaluate model performance using classification metrics.
- Apply Grad-CAM for model interpretability.
- Develop an interactive Gradio application for fault diagnosis.

## Dataset

**Dataset:** Case Western Reserve University (CWRU) Bearing Dataset

The project uses Drive-End (DE) vibration recordings.

### Dataset Summary

| Category | Recordings |
|---|---:|
| Outer Race Fault | 56 |
| Ball Fault | 28 |
| Inner Race Fault | 27 |
| Normal | 4 |
| **Total** | **115** |

Sampling frequencies:
- 12,000 Hz
- 48,000 Hz

The 48 kHz recordings were resampled to 12 kHz to maintain a consistent sampling frequency.

The dataset was divided at the recording level:

| Split | Recordings |
|---|---:|
| Training | 81 |
| Validation | 17 |
| Testing | 17 |

This approach helps reduce data leakage between training, validation, and testing sets.

## Project Workflow

1. Load CWRU `.mat` vibration recordings.
2. Select and inspect Drive-End signals.
3. Resample 48 kHz recordings to 12 kHz.
4. Segment signals into windows of 2048 samples.
5. Apply Short-Time Fourier Transform (STFT).
6. Generate and normalize spectrograms.
7. Train Custom CNN and ResNet18 models.
8. Evaluate model performance.
9. Apply Grad-CAM for visual explanations.
10. Integrate trained models into a Gradio application.

## Deep Learning Models

### 1. Custom CNN

A custom Convolutional Neural Network designed to learn fault-related patterns from spectrogram images.

Architecture includes:
- Convolutional layers
- Batch Normalization
- Max Pooling
- Dropout
- Global Average Pooling
- Dense layers
- Softmax output layer

### 2. ResNet18

A pretrained ResNet18 architecture used through KerasHub for transfer learning.

The pretrained backbone was frozen, and a trainable classification head was added for the four bearing classes.

## Model Performance

### Test Results

| Evaluation Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Window-Level Test Accuracy | 96.84% | 88.83% |
| Recording-Level Accuracy | 94.12% | 94.12% |

The Custom CNN achieved higher window-level test accuracy, while both models achieved the same recording-level accuracy on the 17 test recordings.

These results represent performance on the selected CWRU test split and should not be interpreted as guaranteed performance on unseen industrial machines.

## Explainable AI – Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize the spectrogram regions that contribute to a model's prediction.

It helps make model predictions more interpretable.

Both models have Grad-CAM implementations:

- Custom CNN: `conv2d_2`
- ResNet18: `stack3_block1_2_conv`

## Gradio Application

The project includes an interactive Gradio interface that allows users to:

- Upload `.mat` vibration recordings.
- Select Custom CNN or ResNet18.
- Generate fault predictions.
- View prediction confidence and class probabilities.
- Visualize spectrograms.
- Inspect Grad-CAM heatmaps.

## Technologies Used

- Python
- TensorFlow
- Keras
- KerasHub
- NumPy
- SciPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Gradio
- Jupyter Notebook

## Project Structure

```text
Motor-Bearing-Fault-Diagnosis/
│
├── dataset/
│   └── raw/
│
├── notebooks/
│   └── bearing_fault_diagnosis.ipynb
│
├── models/
│   ├── final_custom_cnn.keras
│   └── final_resnet18.keras
│
├── app/
│   └── app.py
│
├── outputs/
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The structure above describes the intended project organization. Actual files may vary depending on the uploaded repository contents.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/amiryousra989-web/Motor-Bearing-Fault-Diagnosis.git
```

### 2. Open the Project Folder

```bash
cd Motor-Bearing-Fault-Diagnosis
```

### 3. Create a Virtual Environment

```bash
py -3.13 -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

If required packages are missing, install them using:

```bash
pip install numpy scipy pandas matplotlib seaborn scikit-learn tensorflow keras keras-hub gradio jupyter ipykernel
```

### 5. Dataset Setup

Download the CWRU `.mat` dataset and place the required recordings in the project's dataset directory.

Make sure the dataset paths in the notebook or application match your local folder structure.

### 6. Run the Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
notebooks/bearing_fault_diagnosis.ipynb
```

Run cells in sequence.

**Important:** Training cells are required only when retraining the models. If the trained model files are already available, you do not need to train them again just to launch the application.

### 7. Run the Gradio Application

Navigate to the app directory:

```bash
cd app
```

Run:

```bash
python app.py
```

Open the local Gradio URL displayed in the terminal.

Make sure the saved model paths and required dataset files are correctly configured before launching the application.

## Limitations

- The Normal class has only four recordings, resulting in significant class imbalance.
- Evaluation was performed on a held-out split of the CWRU dataset.
- Performance on other machines and real-world industrial environments requires further testing.
- Grad-CAM provides visual explanations but does not prove the complete reasoning behind a model's prediction.

## Future Improvements

- Include more diverse bearing datasets.
- Improve the number of Normal class recordings.
- Evaluate models on independent datasets.
- Explore additional deep learning architectures.
- Improve real-time vibration monitoring capabilities.
- Enhance the diagnostic interface.

## Team Members

- Muhammad Imran
- Yousra Amir
- Qurssam Fatima
- Aqsa Noor
- Zaid Azhar

**Project Supervisor:** Mr. Haseeb Ali

## Acknowledgement

We acknowledge Case Western Reserve University for providing the bearing vibration dataset used in this academic project.

## License

This project is developed for academic and educational purposes. Please check the original dataset's terms before redistributing its recordings.
