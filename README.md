# Used Car Price Prediction

A machine learning project that predicts used car prices based on various features like brand, mileage, age, and fuel type using multiple regression models.

## Features

- **Comprehensive EDA**: Identifies price trends and correlations across different car attributes
- **Feature Engineering**: Creates derived features to improve model performance
- **Multiple Models**: Implements and compares Linear Regression, Random Forest, XGBoost, and Gradient Boosting
- **Visualizations**: Clear visualizations to communicate insights about factors affecting car valuations

## Project Structure

```
Used-Car-Price-Prediction/
├── data/                    # Dataset directory
│   └── used_cars.csv       # Generated dataset
├── notebooks/
│   └── used_car_price_prediction.ipynb  # Main analysis notebook
├── src/
│   ├── __init__.py         # Package initialization
│   ├── data_generator.py   # Synthetic data generation
│   ├── eda.py              # Exploratory data analysis
│   ├── preprocessing.py    # Feature engineering and preprocessing
│   └── models.py           # ML models and evaluation
├── visualizations/         # Saved plots and figures
├── requirements.txt        # Project dependencies
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/Used-Car-Price-Prediction.git
cd Used-Car-Price-Prediction

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Generate Dataset and Run Analysis

```python
from src.data_generator import generate_used_car_dataset, save_dataset
from src.preprocessing import prepare_data
from src.models import train_and_evaluate

# Generate dataset
df = generate_used_car_dataset(n_samples=5000)
save_dataset(df, 'data/used_cars.csv')

# Prepare data
X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

# Train and evaluate models
predictor = train_and_evaluate(X_train, X_test, y_train, y_test,
                                preprocessor.get_feature_names())
```

### Run Jupyter Notebook

```bash
jupyter notebook notebooks/used_car_price_prediction.ipynb
```

## Dataset Features

| Feature | Description |
|---------|-------------|
| brand | Car manufacturer (Toyota, BMW, Mercedes, etc.) |
| model_year | Year of manufacture |
| age | Age of the car in years |
| mileage | Total miles driven |
| fuel_type | Petrol, Diesel, Hybrid, Electric, CNG |
| transmission | Manual, Automatic, CVT |
| body_type | Sedan, SUV, Hatchback, Coupe, etc. |
| engine_size | Engine displacement in liters |
| num_owners | Number of previous owners |
| seats | Number of seats |
| mpg | Miles per gallon (fuel efficiency) |
| price | Target variable - car price in USD |

## Models Implemented

1. **Linear Regression**: Baseline model for price prediction
2. **Ridge Regression**: Linear model with L2 regularization
3. **Random Forest**: Ensemble method using multiple decision trees
4. **Gradient Boosting**: Sequential ensemble method
5. **XGBoost**: Optimized gradient boosting implementation

## Key Findings

- **Age and Mileage**: Strongest predictors of car price due to depreciation
- **Brand Premium**: Luxury brands (BMW, Mercedes, Audi, Lexus) command higher prices
- **Fuel Type Impact**: Electric and hybrid vehicles have higher valuations
- **Model Performance**: Ensemble methods (XGBoost, Random Forest) outperform linear models
- **Body Type**: SUVs and Pickups generally have higher valuations than sedans

## Technologies Used

- **Python 3.8+**
- **pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **scikit-learn**: Machine learning models and preprocessing
- **XGBoost**: Gradient boosting implementation
- **Matplotlib & Seaborn**: Data visualization
- **Jupyter**: Interactive notebook environment

## License

MIT License
