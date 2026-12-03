# 🥕 Vegetable & Fruit Image Classification - CNN vs. Transfer Learning

## 📌 Description

This project is an image classification system that recognizes **36 kinds of fruits and vegetables** from a single photo. It covers the full machine learning pipeline: exploratory data analysis, preprocessing, data augmentation, training, evaluation, model comparison and inference, ending with a **Streamlit** web app where you can upload an image and see the top predictions.

Two models are trained and compared on the same data:

- **Baseline CNN**: a small convolutional network built from scratch (3 Conv2D–BatchNorm–MaxPool blocks, ~136K parameters), reaching **52.6%** test accuracy.
- **MobileNetV2 Transfer Learning**: an ImageNet-pretrained backbone trained in two stages (feature extraction, then fine-tuning), reaching **86.3%** test accuracy and **0.91** macro F1-score on 409 test images.

MobileNetV2 is selected as the final model used by the demo app. The evaluation module reports per-class metrics, confusion matrices and the most frequently confused class pairs, so the strengths and weaknesses of each model can be analyzed rather than judged on accuracy alone.

It was built as a term project for the **Machine Learning** course. All hyperparameters and paths live in a single config file (`configs/config.py`), and the unit tests run on synthetic data, so they don't need the real dataset.

## 🚀 Features

**Data pipeline (`src/data/`)**
- EDA: class distribution, sample images, image size distribution, corrupted image and class imbalance detection
- Separate train / validation / test preprocessing; augmentation is applied to the training set only (no data leakage)
- Automatic `class_weight` computation when the dataset is imbalanced

**Models (`src/models/`)**
- Baseline CNN built from scratch
- MobileNetV2 transfer learning with a two-stage schedule: frozen backbone, then fine-tuning with a small learning rate
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

**Evaluation (`src/evaluation/`)**
- Accuracy, precision, recall and F1-score (macro and weighted), plus a per-class classification report
- Confusion matrix heatmap with automatic detection of the most confused class pairs
- Error analysis: grids of correct and misclassified images with their confidence
- Training vs. validation curves with an automatic overfitting / underfitting check
- Auto-generated Markdown report (`reports/evaluation_report.md`) and model comparison table

**Demo app (`app/streamlit_app.py`)**
- Prediction tab: upload and preview an image, get the predicted class, confidence and Top-K chart, with a prediction history for the session
- Model tab: architecture, parameter count and training settings
- Evaluation tab: test metrics, confusion matrix and training curves
- Switch between the two models in the sidebar to compare them on the same image (when both checkpoints are present)
- Error handling for corrupted files, unsupported formats, missing checkpoints and missing reports

## 🧠 Key Concepts

| Concept | Meaning |
|---|---|
| **Transfer learning** | Reusing a network pretrained on ImageNet so it starts with general visual features instead of learning from zero, which works well with ~100 images per class |
| **Feature extraction → fine-tuning** | Stage 1 trains only the new classification head on top of a frozen backbone; stage 2 unfreezes the top layers and trains them with a 10× smaller learning rate |
| **Data augmentation** | Random flips, rotations, zooms, shifts, contrast and brightness changes on training images to make the model robust to variations it has not seen |
| **Macro F1-score** | Average of per-class F1-scores, so every class counts equally regardless of how many images it has |
| **Confusion matrix** | Table of true vs. predicted classes that shows exactly which classes the model mixes up |

## 📊 Results

Measured on the test split (409 images, 36 classes):

| Model | Test Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) | Parameters | Training Time |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 52.6% | 0.590 | 0.549 | 0.522 | 136K | 45.5 min |
| **MobileNetV2 Transfer** | **86.3%** | **0.947** | **0.905** | **0.905** | 2.6M | 31.9 min |

- MobileNetV2 shows a good fit: train accuracy 91.9% vs. validation accuracy 85.8% (gap 6.1%).
- Visually similar classes are the hardest, for example `corn` vs. `sweetcorn`.

| MobileNetV2 training curves | MobileNetV2 confusion matrix |
|---|---|
| ![Training curves](reports/figures/mobilenetv2_transfer_training_curves.png) | ![Confusion matrix](reports/figures/mobilenetv2_transfer_confusion_matrix.png) |

## 🔑 Demo Scenarios

| Scenario | Steps | What to observe |
|---|---|---|
| **1. Single prediction** | Tab *Dự đoán*, upload a photo of a fruit or vegetable | Predicted class, confidence and Top-K bar chart |
| **2. Model comparison** | Train the baseline (`python -m src.training.train --model baseline`), then switch the model in the sidebar and predict the same image again | The baseline CNN is far less confident and more often wrong |
| **3. Look-alike classes** | Upload an image of corn, then of sweetcorn | The two classes compete in the Top-K chart |
| **4. Invalid input** | Upload a corrupted or non-image file | A clear error message instead of a crash |
| **5. Evaluation** | Tab *Kết quả đánh giá* | Test metrics, confusion matrix and training curves of each model |

## 🛠️ Technologies Used

- Python 3.11
- TensorFlow / Keras 2.16 (models and training)
- Streamlit (web interface)
- scikit-learn (metrics)
- NumPy, pandas, Pillow, OpenCV (data handling)
- Matplotlib, Seaborn (charts)
- pytest (unit tests)

## 📂 Project Structure

```
vegetable-classifier-cnn-transfer-learning/
│
├── app/
│   └── streamlit_app.py          # Streamlit demo: prediction, model info, evaluation
├── configs/
│   └── config.py                 # All hyperparameters and paths in one place
├── src/
│   ├── data/                     # Dataset loader, class weights, augmentation, EDA
│   ├── features/                 # HOG features and PCA wrapper (classical ML experiments)
│   ├── models/                   # Baseline CNN, MobileNetV2 transfer model, classical SVM
│   ├── training/train.py         # Training pipeline for both models
│   ├── evaluation/               # Metrics, confusion matrix, error analysis, curves, report
│   ├── inference/predict.py      # Single-image prediction (shared by CLI and app)
│   └── utils/logger.py           # Logging setup
├── scripts/
│   └── download_dataset.py       # Downloads the dataset from Kaggle
├── notebooks/
│   └── EDA.ipynb                 # Exploratory data analysis
├── tests/                        # Unit tests on synthetic data
├── checkpoints/
│   └── mobilenetv2_transfer.keras  # Trained final model (used by the app)
├── reports/                      # Metrics (JSON/CSV), evaluation report, figures, training logs
├── data/raw/                     # Dataset (not committed, see How to Run)
├── create_test_dataset.py        # Generates a tiny synthetic dataset to smoke-test the pipeline
├── requirements.txt              # Python dependencies
└── TRAINING_GUIDE.md             # Step-by-step training guide (Vietnamese)
```

## ▶️ How to Run

**1. Clone the repository**

```bash
git clone https://github.com/giapchithanh06/vegetable-classifier-cnn-transfer-learning.git
cd vegetable-classifier-cnn-transfer-learning
```

**2. Create a virtual environment and install dependencies** (Python 3.11 recommended)

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

**3. Start the demo app**

The trained MobileNetV2 model is included in `checkpoints/`, so the app works right after installation:

```bash
streamlit run app/streamlit_app.py
```

The browser opens at `http://localhost:8501`. The first load takes a while because TensorFlow and the model are being loaded.

**4. Predict a single image from the command line (optional)**

```bash
python -m src.inference.predict path/to/image.jpg --checkpoint checkpoints/mobilenetv2_transfer.keras
```

**5. Train and evaluate from scratch (optional)**

```bash
python scripts/download_dataset.py                 # needs a Kaggle API token
python -m src.training.train --model both          # baseline CNN + MobileNetV2
python -m src.evaluation.evaluate --compare        # metrics, figures and comparison table
```

See [`TRAINING_GUIDE.md`](TRAINING_GUIDE.md) for a detailed walkthrough, including running on Google Colab or Kaggle Notebooks.

**6. Run the tests (optional)**

```bash
pytest tests/ -v
```

## ⚠️ About the Data

The dataset is **not included** in this repository because of its size (~2 GB). This project uses [Fruit and Vegetable Image Recognition](https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition) by Kritik Seth on Kaggle: 36 classes split into train, validation and test folders, with roughly 100 training images per class. Download it with `scripts/download_dataset.py` or manually into `data/raw/`.

All rights to the images belong to the dataset author.

## 🔮 Future Improvements

- Try larger backbones such as EfficientNet and compare accuracy against model size
- Merge or relabel look-alike classes (`corn` / `sweetcorn`, `bell pepper` / `capsicum` / `paprika`)
- Add Grad-CAM heatmaps in the app to show which part of the image drove the prediction
- Export the model to TensorFlow Lite for mobile use
- Add camera input to the demo app

## 📚 References

- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks", *CVPR*, 2018. [doi:10.1109/CVPR.2018.00474](https://doi.org/10.1109/CVPR.2018.00474)
- J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei, "ImageNet: A Large-Scale Hierarchical Image Database", *CVPR*, 2009. [doi:10.1109/CVPR.2009.5206848](https://doi.org/10.1109/CVPR.2009.5206848)
- S. Ioffe, C. Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift", *ICML*, 2015.
- K. Seth, "Fruit and Vegetable Image Recognition" [Dataset], Kaggle. [kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition](https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition)

## 👨‍💻 Authors

**Giáp Chí Thanh**

Student Project: Vegetable & Fruit Image Classification, Machine Learning course, Software Engineering, Ho Chi Minh City University of Industry and Trade (HUIT).

GitHub: [@giapchithanh06](https://github.com/giapchithanh06) · Email: chithanhgiap0409@gmail.com

## 📄 License

This project is intended for educational and learning purposes only.
