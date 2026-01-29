# Hydrogen Engine AI Analysis

This project analyzes the combustion stability and knocking characteristics of a Hydrogen-enriched Diesel engine using Machine Learning.

## 📌 Project Overview
The system ingests raw cylinder pressure data from experimental runs, applies advanced signal processing (Savitzky-Golay smoothing) to filter sensor noise, and uses an **XGBoost Regressor** to predict the onset of engine knocking (ROPR > 27 bar/deg).

It includes a dual-model approach:
1.  **XGBoost**: For high-accuracy interpolation within the experimental range (H0-H35).
2.  **Polynomial Regression**: For physical extrapolation to pure Hydrogen (H100).

## 📂 Project Structure
- `hydrogen_prediction_model.py`: **Main Script**. Runs the full pipeline (Data Loading $\to$ Training $\to$ Plotting).
- `Data_Hydrogen/`: Contains the raw Excel experimental files (`Run 1.xlsx` through `Run 8.xlsx`).
- `Graphs/Hydrogen_Final/`: Outputs of the analysis, including:
    - `final_prediction_H100.png`: The Knock Intensity forecast constant to H100.
    - `load_hydrogen_contour.png`: Heatmap showing the high-risk zones (High Load + High H2).

## 🚀 Quick Start

### 1. Install Dependencies
Ensure you have Python installed, then run:
```bash
pip install pandas numpy xgboost matplotlib scipy scikit-learn openpyxl
```

### 2. Run the Analysis
Execute the main script:
```bash
python hydrogen_prediction_model.py
```
This will:
1.  Extract ~44 data points from the raw Run files.
2.  Train the AI models (Cross-Validation Score will be displayed).
3.  Generate all analysis plots in the `Graphs` folder.

## 📊 Key Findings
- **Baseline Correction**: The raw sensor data contained high-frequency noise. After signal processing, the correct Baseline Diesel ROPR is **~18.3 bar/deg**.
- **Knocking Limit**: The calibrated safety threshold is **27.4 bar/deg**.
- **Prediction**:
    - **H35**: Severe Knocking (ROPR > 40).
    - **H100**: Extreme Knocking (ROPR > 80+).
    - **Load Effect**: Knocking intensity increases linearly with Engine Load.

---
*Ready for GitHub Push.*
