
# Mirage News: AI-Generated Fake News Detection with RoBERTa+ViT

## 🛑 The Problem: AI-Generated Misinformation
In the era of generative AI, creating hyper-realistic fake news images has become trivial. This poses a significant threat to information integrity, as distinguishing between authentic photojournalism and synthetic propaganda is increasingly difficult for the human eye. This project addresses the challenge of automated **Synthetic Image Detection** to safeguard digital news ecosystems.

## 🚀 Project Overview
This repository implements a robust image classification pipeline using the **Vision Transformer (ViT)** architecture to classify news photographs as either **Real** (authentic) or **Fake** (AI-generated). By leveraging the `anson-huang/mirage-news` dataset, the model learns to identify subtle artifacts and structural inconsistencies inherent in synthetic imagery.

### Key Features
- **State-of-the-Art Architecture:** Utilizes `google/vit-base-patch16-224` pretrained on ImageNet.
- **End-to-End Pipeline:** Includes data ingestion via HuggingFace `datasets`, custom PyTorch data loaders, and a fine-tuned classification head.
- **Evaluation Suite:** Comprehensive metrics including Accuracy, F1-Score, Confusion Matrices, and visual analysis of model failure modes.

## 📊 Dataset
The **Mirage News** dataset consists of:
- **Real:** Authentic news photographs.
- **Fake:** AI-generated images mimicking news content.
- **Split:** 70% Training | 15% Validation | 15% Testing.

## 🛠️ Technical Stack
- **Framework:** PyTorch
- **Model Hub:** HuggingFace Transformers
- **Visualization:** Matplotlib, Seaborn
- **Preprocessing:** ViTImageProcessor (Feature Extraction)

## 📈 Performance Results
The model achieved exceptional results on the held-out test set:

| Metric | Value |
| :--- | :--- |
| **Accuracy** | **97.00%** |
| **F1-Score** | **0.9700** |

### Confusion Matrix Highlights
- **Real Class Recall:** ~97%
- **Fake Class Recall:** ~97%
- The balanced performance across both classes indicates that the model is highly effective at minimizing both False Positives (censorship of real news) and False Negatives (leakage of fake news).

## 🔍 How It Works
1. **Patching:** The ViT divides input images (224x224) into 16x16 patches.
2. **Linear Projection:** These patches are embedded into a 768-dimensional space.
3. **Transformer Encoder:** Self-attention mechanisms allow the model to capture global dependencies across the image, helping it spot non-local inconsistencies typical in AI generation.
4. **Classification:** A custom MLP head outputs the final probability for 'Real' vs 'Fake'.

## 📁 Project Structure
- `best_vit_model.pth`: The saved weights of the top-performing model.
- `training_curves.png`: Loss and accuracy progression over time.
- `confusion_matrix.png`: Detailed class-wise performance breakdown.
- `prediction_samples.png`: Visual verification of correct and incorrect classifications.
```
