# Mechanical Simulation Analysis: Hydrogen & Pentanal

This repository contains AI-driven analysis for two distinct alternative fuel studies: **Hydrogen-Enriched Diesel** and **Diesel-Pentanol Blends**.

## 1. Hydrogen Engine Analysis
**Objective**: Predict the onset of engine knocking in a Hydrogen-enriched Diesel engine.

- **Main Script**: `hydrogen_prediction_model.py`
- **Data**: `Data_Hydrogen/` (Runs 1-8)
- **Methodology**:
    - **Signal Processing**: Window-51 Savitzky-Golay smoothing to filter sensor noise.
    - **Models**:
        - **XGBoost**: For accurate interpolation (H0-H35).
        - **Polynomial Regression**: For physical extrapolation to H100.
- **Key Finding**: Knocking intensity increases linearly with load. Pure Hydrogen (H100) is predicted to cause extreme knocking (>80 bar/deg ROPR).
- **Outputs**: See `Graphs/Hydrogen_Final/`.

## 2. Diesel-Pentanol Analysis
**Objective**: Optimize Diesel-Pentanol blends for Performance (BTE) and Emissions (NOx, Smoke).

- **Main Analysis**: `diesel_pentanol_ai.ipynb` (Jupyter Notebook)
- **Data**: `Data_Pentanal/`
- **Methodology**:
    - **Models**: XGBoost Regressors for BTE, NOx, Smoke, etc.
    - **Optimization**: Differential Evolution to find the optimal blend ratio.
- **Outputs**: See `Reports/` and `TrainedModels/`.

## 🚀 Usage

### Dependencies
```bash
pip install pandas numpy xgboost matplotlib scipy scikit-learn openpyxl jupyter
```

### Running the Analysis
**For Hydrogen:**
```bash
python hydrogen_prediction_model.py
```

**For Pentanol:**
Open `diesel_pentanol_ai.ipynb` in Jupyter Notebook or VS Code to run the interactive analysis.

## 📂 Repository Structure
- `Data_*/`: Raw experimental data.
- `Graphs/`: Visualizations of combustion and predictions.
- `Reports/`: Detailed performance reports.
- `TrainedModels/`: Saved XGBoost models (JSON format).
