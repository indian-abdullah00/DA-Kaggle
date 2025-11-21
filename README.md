
# DA5401-2025 Data Challenge: Metric Learning for LLM Evaluation

**Author:** Kashif Ayaz Khan – DA25C011  
**Date:** 2025

## 📌 Project Overview
This repository contains the code and analysis for the DA5401 Data Challenge. The objective is to predict a scalar score (1-10) representing how well a Large Language Model (LLM) response adheres to a specific evaluation metric (e.g., "Topic Drift", "Grammatical Correctness").

The core challenge of this dataset was an extreme **class imbalance**; over 90% of the training data had scores between 9.0 and 10.0, making it difficult for models to learn what a "bad" response looks like.

## 📂 Repository Structure

```
├── data/
│   ├── train_data.json       # Original training pairs
│   ├── test_data.json        # Test pairs for submission
│   ├── metric_names.json     # List of metric names
│   └── metric_name_embeddings.npy # Pre-computed embeddings for metrics
├── notebooks/
│   ├── 1_EDA_and_Visualization.ipynb  # Data analysis & Cosine Similarity study
│   └── 2_Model_Training.ipynb         # Main pipeline: Augmentation, Training, Ensembling
├── submissions/
│   └── submission.csv        # Final output
└── README.md
```

## 🛠️ Methodology

### 1. Exploratory Data Analysis (EDA)
- Confirmed massive left-skew in target variable (Mean score ~9.1).
- **Key Finding:** Validated that **Cosine Similarity** between the metric embedding and the response embedding **does not correlate** with the human-assigned score. This necessitated a supervised learning approach rather than a distance-based one.

### 2. Data Engineering (The Fix)
To address the lack of low-scoring examples, I implemented a **Negative Sampling / Metric Swapping** strategy:
- **Technique:** Paired high-quality responses with unrelated metric definitions (e.g., a "Grammar" response paired with a "Topic Drift" metric).
- **Labeling:** Assigned these synthetic pairs low scores (1-5) to force the model to learn the boundaries of specific metrics.
- **Features:** Inputs include raw embeddings, element-wise product, and element-wise difference vectors.

### 3. Model Architecture & Ensembling
The final solution uses an ensemble of two distinct models to balance bias and variance:

1.  **Baseline Model (Sklearn MLP):** 
    - Trained on original data.
    - Captures the general high-scoring trend.
    - *Bias:* Optimistic.
2.  **ThesisNet (PyTorch Custom MLP):**
    - Trained on Original + Augmented (Synthetic Negative) data.
    - Deep architecture (2048 -> 512 -> 128) with Dropout.
    - *Bias:* Pessimistic (aggressively penalizes mismatches).

**Final Prediction:** Simple average of Model 1 and Model 2.

## 🚀 How to Run

### Prerequisites
Ensure you have the following libraries installed:
```bash
pip install numpy pandas torch scikit-learn transformers sentence-transformers matplotlib tqdm
```

### Execution
1.  **Embedding Generation:**
    The code uses `google/embeddinggemma-300m`. Ensure you have GPU access (or load the pre-computed `.npy` files if available).

2.  **Run the Training Pipeline:**
    Open `2_Model_Training.ipynb` and run all cells. The script will:
    - Load JSON data.
    - Generate/Load embeddings.
    - Create synthetic negative samples (Data Augmentation).
    - Train the Sklearn Baseline.
    - Train the PyTorch ThesisNet.
    - Generate the ensemble prediction.

## 📊 Performance Results

| Model | Test RMSE | Description |
| :--- | :--- | :--- |
| **Baseline (Sklearn)** | 3.331 | Over-predicted high scores due to dataset skew. |
| **ThesisNet (Augmented)** | 3.091 | Better discrimination but over-corrected (too pessimistic). |
| **Ensemble (Final)** | **2.661** | **Best Performance.** Biases cancelled out. |

## 📝 Note on Embeddings
The code assumes the use of `google/embeddinggemma-300m`. If running in a Kaggle environment, ensure the model is added to the input path.
```
