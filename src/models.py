"""
Machine Learning Models for Used Car Price Prediction.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from typing import Dict, Any, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class CarPricePredictor:
    """Wrapper class for training and evaluating car price prediction models."""

    def __init__(self):
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict[str, float]] = {}
        self.feature_importance: Dict[str, pd.DataFrame] = {}

    def train_linear_regression(self, X_train: np.ndarray, y_train: np.ndarray) -> LinearRegression:
        """Train a Linear Regression model."""
        model = LinearRegression()
        model.fit(X_train, y_train)
        self.models['Linear Regression'] = model
        print("Linear Regression trained successfully!")
        return model

    def train_ridge_regression(self, X_train: np.ndarray, y_train: np.ndarray,
                                alpha: float = 1.0) -> Ridge:
        """Train a Ridge Regression model."""
        model = Ridge(alpha=alpha)
        model.fit(X_train, y_train)
        self.models['Ridge Regression'] = model
        print(f"Ridge Regression (alpha={alpha}) trained successfully!")
        return model

    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray,
                            n_estimators: int = 100,
                            max_depth: Optional[int] = 15,
                            min_samples_split: int = 5,
                            random_state: int = 42) -> RandomForestRegressor:
        """Train a Random Forest model."""
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        self.models['Random Forest'] = model
        print(f"Random Forest (n_estimators={n_estimators}, max_depth={max_depth}) trained successfully!")
        return model

    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray,
                      n_estimators: int = 100,
                      max_depth: int = 6,
                      learning_rate: float = 0.1,
                      random_state: int = 42) -> XGBRegressor:
        """Train an XGBoost model."""
        model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        )
        model.fit(X_train, y_train)
        self.models['XGBoost'] = model
        print(f"XGBoost (n_estimators={n_estimators}, max_depth={max_depth}, lr={learning_rate}) trained successfully!")
        return model

    def train_gradient_boosting(self, X_train: np.ndarray, y_train: np.ndarray,
                                 n_estimators: int = 100,
                                 max_depth: int = 5,
                                 learning_rate: float = 0.1,
                                 random_state: int = 42) -> GradientBoostingRegressor:
        """Train a Gradient Boosting model."""
        model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state
        )
        model.fit(X_train, y_train)
        self.models['Gradient Boosting'] = model
        print(f"Gradient Boosting (n_estimators={n_estimators}, max_depth={max_depth}) trained successfully!")
        return model

    def evaluate_model(self, model_name: str, X_test: np.ndarray,
                       y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate a trained model."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Train it first.")

        model = self.models[model_name]
        y_pred = model.predict(X_test)

        metrics = {
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            'MAE': mean_absolute_error(y_test, y_pred),
            'R2': r2_score(y_test, y_pred),
            'MAPE': np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        }

        self.results[model_name] = metrics
        return metrics

    def evaluate_all_models(self, X_test: np.ndarray,
                            y_test: np.ndarray) -> pd.DataFrame:
        """Evaluate all trained models and return comparison."""
        for model_name in self.models.keys():
            self.evaluate_model(model_name, X_test, y_test)

        results_df = pd.DataFrame(self.results).T
        results_df = results_df.round(2)
        return results_df

    def get_feature_importance(self, model_name: str,
                                feature_names: list) -> pd.DataFrame:
        """Get feature importance for tree-based models."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")

        model = self.models[model_name]

        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_)
        else:
            raise ValueError(f"Model '{model_name}' does not have feature importance.")

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        self.feature_importance[model_name] = importance_df
        return importance_df

    def plot_model_comparison(self, save_path: Optional[str] = None):
        """Plot comparison of model performance."""
        if not self.results:
            raise ValueError("No results available. Evaluate models first.")

        results_df = pd.DataFrame(self.results).T

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        metrics = ['RMSE', 'MAE', 'R2', 'MAPE']
        colors = ['steelblue', 'coral', 'seagreen', 'mediumpurple']

        for ax, metric, color in zip(axes.flatten(), metrics, colors):
            values = results_df[metric].sort_values(ascending=(metric != 'R2'))
            bars = ax.barh(values.index, values.values, color=color, edgecolor='black')
            ax.set_xlabel(metric)
            ax.set_title(f'Model Comparison - {metric}')

            # Add value labels
            for bar, value in zip(bars, values.values):
                ax.text(value, bar.get_y() + bar.get_height()/2,
                        f'{value:.2f}', va='center', fontsize=10)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_feature_importance(self, model_name: str, top_n: int = 15,
                                 save_path: Optional[str] = None):
        """Plot feature importance for a specific model."""
        if model_name not in self.feature_importance:
            raise ValueError(f"Feature importance for '{model_name}' not available.")

        importance_df = self.feature_importance[model_name].head(top_n)

        fig, ax = plt.subplots(figsize=(10, 8))

        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(importance_df)))[::-1]
        bars = ax.barh(importance_df['feature'], importance_df['importance'],
                       color=colors, edgecolor='black')

        ax.set_xlabel('Importance')
        ax.set_ylabel('Feature')
        ax.set_title(f'Top {top_n} Feature Importance - {model_name}')
        ax.invert_yaxis()

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_predictions_vs_actual(self, model_name: str, X_test: np.ndarray,
                                    y_test: np.ndarray, save_path: Optional[str] = None):
        """Plot predicted vs actual prices."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")

        y_pred = self.models[model_name].predict(X_test)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Scatter plot
        axes[0].scatter(y_test, y_pred, alpha=0.5, s=30, c='steelblue')
        max_val = max(y_test.max(), y_pred.max())
        axes[0].plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        axes[0].set_xlabel('Actual Price ($)')
        axes[0].set_ylabel('Predicted Price ($)')
        axes[0].set_title(f'{model_name}: Predicted vs Actual Price')
        axes[0].legend()

        # Residuals
        residuals = y_test - y_pred
        axes[1].hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        axes[1].axvline(0, color='red', linestyle='--', linewidth=2)
        axes[1].set_xlabel('Residual ($)')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title(f'{model_name}: Residual Distribution')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train all available models."""
        print("\n" + "=" * 50)
        print("TRAINING MODELS")
        print("=" * 50 + "\n")

        self.train_linear_regression(X_train, y_train)
        self.train_ridge_regression(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_gradient_boosting(X_train, y_train)
        self.train_xgboost(X_train, y_train)

        print("\nAll models trained successfully!")

    def get_best_model(self) -> Tuple[str, Any]:
        """Get the best performing model based on R2 score."""
        if not self.results:
            raise ValueError("No results available. Evaluate models first.")

        best_model_name = max(self.results, key=lambda x: self.results[x]['R2'])
        return best_model_name, self.models[best_model_name]


def train_and_evaluate(X_train: np.ndarray, X_test: np.ndarray,
                       y_train: np.ndarray, y_test: np.ndarray,
                       feature_names: list) -> CarPricePredictor:
    """
    Train all models and evaluate them.

    Returns:
        CarPricePredictor instance with trained models
    """
    predictor = CarPricePredictor()

    # Train all models
    predictor.train_all_models(X_train, y_train)

    # Evaluate all models
    print("\n" + "=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50 + "\n")

    results = predictor.evaluate_all_models(X_test, y_test)
    print("\nModel Performance Comparison:")
    print(results)

    # Get feature importance for tree-based models
    for model_name in ['Random Forest', 'XGBoost', 'Gradient Boosting']:
        predictor.get_feature_importance(model_name, feature_names)

    # Get best model
    best_name, best_model = predictor.get_best_model()
    print(f"\nBest Model: {best_name} (R2: {predictor.results[best_name]['R2']:.4f})")

    return predictor


if __name__ == "__main__":
    from preprocessing import prepare_data

    # Load and prepare data
    df = pd.read_csv('data/used_cars.csv')
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

    # Train and evaluate models
    predictor = train_and_evaluate(X_train, X_test, y_train, y_test,
                                    preprocessor.get_feature_names())

    # Generate visualizations
    predictor.plot_model_comparison(save_path='visualizations/model_comparison.png')
    predictor.plot_feature_importance('XGBoost', save_path='visualizations/feature_importance_xgboost.png')
    predictor.plot_predictions_vs_actual('XGBoost', X_test, y_test,
                                          save_path='visualizations/predictions_vs_actual.png')
