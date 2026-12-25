# 🏠 House Price Prediction Using Machine Learning

**Live demo:** https://house-price-prediction-using-machine-k1x0.onrender.com/

> Hosted on a free plan, so the first load can take a few minutes.

## Overview

A full-stack Machine Learning web application that predicts house prices using property features and a Random Forest Regression model, trained on real house sales from King County, USA.

## Dataset

[House Sales in King County, USA](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction): 21,613 sales from May 2014 to May 2015 (public domain).

## Model Performance

| Metric | Test Score |
|---|---|
| R² | 0.85 |
| Mean Absolute Error | about $73,800 |

Scores are from a 20% test split. The most important features are construction grade, living area and latitude.

## Features

* House Price Prediction
* Random Forest Regression Model
* Flask REST API
* Interactive Frontend
* Model Performance Metrics
* Feature Importance Analysis

## Tech Stack

* Python, Flask, Gunicorn
* Scikit-Learn, Pandas, NumPy
* HTML, CSS, JavaScript
* Render (deployment)

## Installation

```bash
pip install -r requirements.txt
python app.py
```

## Project Structure

```text
House-Price-Prediction-Using-Machine-Learning
│
├── app.py
├── requirements.txt
├── .python-version
├── README.md
├── data
│   └── kc_house_data.csv
├── screenshots
└── templates
    └── index.html
```

## Future Improvements

* Docker Support
* Compare with Gradient Boosting models

## Model results

- Data: King County (USA) house sales
- Model: Random Forest (50 trees, max depth 15)
- R²: 0.849
- MAE: about $73,848

## Limitations

- Trained only on King County data, so predictions don't apply to other regions.
- Prices reflect the period of the dataset, not today's market.

## Author

Parth Borse
