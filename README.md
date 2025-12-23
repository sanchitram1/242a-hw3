# CS 242A Homework 3: Restaurant Rating Prediction

This repository contains the solution to **Problem 2 (Yelp)** from UC Berkeley's CS 242A course Homework 3.

## Overview

The task is to build a classification model that predicts restaurant star ratings on Yelp based on business attributes and review information. The dataset contains 6,272 training samples and 2,688 test samples with 13 features each.

## Dataset

**Features:**
- **Numerical:** `stars` (target), `review_count`
- **Binary:** GoodForKids, BusinessAcceptsCreditCards, BikeParking, ByAppointmentOnly, WheelechairAccessible, OutdoorSeating, RestaurantsReservations, DogsAllowed, Caters
- **Categorical (multi-valued):** Alcohol, WiFi

**Data Characteristics:**
- Training set: 6,272 restaurants
- Test set: 2,688 restaurants
- ~1.1 million total reviews across training data
- Star ratings: 1.0 to 5.0 (distributed with peak at 4.0 stars, mean 3.5)
- Review counts: power-law distributed (median: 47, max: 10,129)
- No missing values in numerical columns; many categorical features have `(Missing)` values

## Analysis

### Exploratory Data Analysis

The notebook includes:

1. **Numerical Distribution Analysis**
   - Star rating distribution (mean: 3.5, std: 0.85)
   - Review count distribution (highly skewed, power-law pattern)
   - Value counts by star rating

2. **Categorical Data**
   - Coverage and frequency of boolean attributes
   - Categorical feature distributions (Alcohol, WiFi)

3. **Relationships with Target**
   - Box plots of star ratings grouped by categorical features

### Key Insights

- Review count follows a power-law distribution with most restaurants having few reviews and a small fraction having many
- Average rating of 3.5 with 4.0 as the mode; very few 1-star ratings
- Categorical features have high missingness, suggesting different business types don't all report the same attributes
- Potential correlation between business amenities and ratings

## Methodology

### Feature Engineering

The solution uses one-hot encoding for binary and categorical features:

- **Binary features:** Encoded to separate columns for TRUE/FALSE/(Missing)
- **Categorical features:** One-hot encoded to handle multi-valued options (e.g., Alcohol: 'full_bar', 'beer_and_wine', 'no')
- **Numerical features:** Standardized via `StandardScaler`

See `amp.py` for the encoding pipeline implementation.

### Models Explored

The notebook implements and compares multiple classification approaches:

1. **Baseline Models**
   - Logistic Regression (with cross-validation)
   - Decision Trees

2. **Ensemble Methods**
   - Random Forest
   - Gradient Boosting
   - Voting Classifier (combining multiple models)

3. **Hyperparameter Tuning**
   - GridSearchCV for systematic parameter search
   - RandomizedSearchCV for efficient exploration
   - K-Fold cross-validation for robust evaluation

### Evaluation Metrics

- Accuracy score on test set
- Confusion matrices for detailed performance analysis
- Cross-validation scores for model stability assessment

## Repository Structure

```
.
├── README.md                   # This file
├── main.ipynb                  # Main Jupyter notebook with full analysis
├── main.html                   # HTML export of notebook
├── amp.py                      # Feature encoding utility script
├── data/
│   ├── yelp242a_train.csv     # Training data (6,272 samples)
│   └── yelp242a_test.csv      # Test data (2,688 samples)
└── pyproject.toml             # Project configuration
```

## Usage

### Running the Notebook

```bash
jupyter notebook main.ipynb
```

Or convert to Python:

```bash
jupyter nbconvert --to script main.ipynb
```

### Feature Encoding Example

```python
from amp import encode_features

# Encode training and test data
encoded_train = encode_features(train)
encoded_test = encode_features(test)
```

## Dependencies

- numpy
- pandas
- scikit-learn (BaseEstimator, ClassifierMixin, ensemble models, metrics, preprocessing)
- matplotlib
- seaborn

Install via:

```bash
pip install -r requirements.txt
# or
uv pip install -r requirements.txt
```

## Results

The notebook demonstrates systematic model development from exploratory analysis through feature engineering to model selection and evaluation. The best-performing models leverage ensemble methods (Random Forest, Gradient Boosting) which capture non-linear relationships between amenities and ratings.

## Notes

- The target variable (`stars`) is continuous but likely treated as a classification problem (predicting rating categories)
- High missingness in categorical features suggests data imputation or smart missing value handling strategies
- Power-law distribution of review counts may require feature scaling or log-transformation
- Class imbalance (fewer extreme ratings) may warrant specialized evaluation strategies

## References

- UC Berkeley CS 242A Course Materials
- scikit-learn documentation for model implementations
- Yelp Open Dataset

---

**Course:** CS 242A (Foundations of Data Science)  
**Assignment:** Homework 3, Problem 2  
**Date:** 2024
