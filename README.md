<!-- readme-refresh 2026-11 -->
<div align="center">

# ✍️ Handwritten Digit Classifier

**Classifies handwritten digits with a scaled SVM**

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" /> <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" /> <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" alt="Matplotlib" />

</div>

## Problem statement

Reading handwritten digits (on forms, cheques or postcodes) is a classic first computer-vision task. The goal
here was a small, fast, accurate baseline without deep learning.

## Solution

Train a Support Vector Machine on scikit-learn's 8×8 digits dataset, with the pixel values standardised
first, and check it on images it has never seen.

## ✨ Highlights

- scikit-learn's 8×8 digits dataset
- Scaled SVM: 98% accuracy on 360 held-out images

<!-- body -->
Classifies 8x8 handwritten digit images (scikit-learn's digits dataset) with a scaled SVM.
Test accuracy: **0.98** on 360 held-out images.

```bash
pip install scikit-learn matplotlib
python handwriting_recognition.py
```

## Architecture

```
8x8 digit images (1,797) -> flatten to 64 features -> StandardScaler -> SVM
  -> held-out test set (360 images) -> accuracy + sample predictions plot
```

## Tech stack

Python, scikit-learn, Matplotlib.

## Setup

```bash
pip install -r requirements.txt
python handwriting_recognition.py
```

## Results

98% accuracy on 360 held-out images.

## Limitations and future work

- 8×8 images are far smaller than real scans; a CNN on MNIST/EMNIST would generalise better.
- No confusion-matrix report saved yet.


---

<div align="center"><sub>Built by <a href="https://github.com/Mokshitsharma">Mokshit Sharma</a> · <a href="https://mokshitsharma27.vercel.app/">Portfolio</a> · <a href="https://www.linkedin.com/in/mokshit-sharma-75b5ab305">LinkedIn</a></sub></div>

<!-- 8-layer -->
