# Smartphone Addiction Prediction – OCR & Machine Learning Web App

## Project Overview
An end-to-end **Computer Vision and Machine Learning** web application that detects smartphone addiction levels and analyzes screen-time usage patterns. The pipeline extracts usage metrics directly from device screenshots using **OCR**, processes and expands structured feature datasets, and classifies addiction risk using trained **Decision Tree** and **Random Forest** models served through an interactive web interface.

## How It Works (End-to-End Pipeline)
1. **OCR Feature Extraction (`extractor.py`):** Extracts screen-time, app usage, and notification metrics from input images using Optical Character Recognition and Computer Vision.
2. **Dataset Construction (`build_dataset.py`, `expand_dataset.py`):** Structures extracted attributes into `features.csv` and augments training samples for robust model generalization.
3. **Model Training & Evaluation (`train_model.py`):** Trains and compares **Decision Tree** (`decision_tree.pkl`) and **Random Forest** (`random_forest.pkl`) classifiers, logging evaluation metrics in `accuracy_summary.json`.
4. **Interactive Web Application (`app.py`, `index.html`, `run.py`):** Provides a browser-based interface where users can upload screen-time screenshots or enter usage metrics to receive instant addiction level predictions.

## Repository Structure
- `app.py` / `run.py` – Backend web application and entry-point runner
- `index.html` – Frontend user interface for uploading screenshots and viewing predictions
- `extractor.py` – OCR and Computer Vision module for parsing usage statistics
- `build_dataset.py` & `expand_dataset.py` – Data preprocessing and dataset generation scripts
- `train_model.py` – Machine Learning training pipeline
- `decision_tree.pkl`, `random_forest.pkl`, `label_encoder.pkl` – Serialized ML models and target label encoder
- `features.csv`, `feature_cols.json`, `accuracy_summary.json` – Processed dataset, feature schema, and model accuracy summary
- `requirements.txt` – Python dependencies required to run the project

## Setup & Usage
1. Install required dependencies:
   ```bash
   pip install -r requirements.txt

