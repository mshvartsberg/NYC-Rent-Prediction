# NYC Apartment Rent Prediction

## DS4420 Final Project

### Authors: Meggan Shvartsberg, Rishi Urs, Xinyi Xu

**Problem:** How effectively can machine learning models use property characteristics and historical rental trends to predict apartment rental prices in New York City?

This project uses NYC rental listings to predict individual apartments' monthly asking rents and forecast weekly median asking rents for comparable apartments. The dataset comes from [The FirstMover Open Data Project](https://www.firstmovernyc.com/open-data).

To compare MLP and Bayesian Ridge Regression, we applied the same data cleaning to the October 2026 listings and used the same training and test sets. Both models use the same eight input features: borough, neighborhood, building type, bedrooms, full bathrooms, half bathrooms, furnished status, and new-development status.

## Models

- **Bayesian Ridge Regression** predicts individual asking rents using the eight input features. It models log rent and converts predictions back to dollars, including 90% prediction intervals.
- **Multilayer perceptron (MLP)** uses the same eight features to learn nonlinear relationships with log asking rent. Bayesian Ridge and MLP are evaluated on the same held-out addresses using MAE, RMSE, and R², with a training-median rent baseline.
- **AR(2) time series** uses listings from October 2025 through October 2026 to forecast weekly median asking rents for Manhattan one-bedroom, one-bathroom apartments using the previous two weeks' medians. Implemented manually with NumPy, and is evaluated using rolling one-week-ahead MAE and RMSE against a previous-week baseline.

## Notebooks

- `bayesian_and_mlp_rent_regression.ipynb` contains data cleaning, the address-based train/test split, and both listing-level models.
- `Project_Time-Series_ar2_NYC-Rent-Forcasting_final.ipynb` combines the monthly data, constructs weekly medians, and evaluates AR(2).

Each notebook can be run from the repository root with a Python environment containing Jupyter, NumPy, pandas, scikit-learn, and Matplotlib. Run cells in order. The time-series notebook also saves a merged CSV and result figures locally.
