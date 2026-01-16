"""
Exploratory Data Analysis for Used Car Price Prediction.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional


def set_plot_style():
    """Set consistent plotting style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12


def plot_price_distribution(df: pd.DataFrame, save_path: Optional[str] = None):
    """Plot the distribution of car prices."""
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    axes[0].hist(df['price'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].set_xlabel('Price ($)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Used Car Prices')
    axes[0].axvline(df['price'].mean(), color='red', linestyle='--', label=f'Mean: ${df["price"].mean():,.0f}')
    axes[0].axvline(df['price'].median(), color='green', linestyle='--', label=f'Median: ${df["price"].median():,.0f}')
    axes[0].legend()

    # Box plot
    axes[1].boxplot(df['price'], vert=True)
    axes[1].set_ylabel('Price ($)')
    axes[1].set_title('Box Plot of Used Car Prices')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_price_by_brand(df: pd.DataFrame, save_path: Optional[str] = None):
    """Plot average price by brand."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    brand_prices = df.groupby('brand')['price'].mean().sort_values(ascending=True)

    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(brand_prices)))
    bars = ax.barh(brand_prices.index, brand_prices.values, color=colors, edgecolor='black')

    ax.set_xlabel('Average Price ($)')
    ax.set_ylabel('Brand')
    ax.set_title('Average Used Car Price by Brand')

    # Add value labels
    for bar, value in zip(bars, brand_prices.values):
        ax.text(value + 500, bar.get_y() + bar.get_height()/2,
                f'${value:,.0f}', va='center', fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_price_vs_mileage(df: pd.DataFrame, save_path: Optional[str] = None):
    """Plot price vs mileage scatter plot."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    scatter = ax.scatter(df['mileage'], df['price'], alpha=0.5, c=df['age'],
                         cmap='coolwarm', s=30)
    cbar = plt.colorbar(scatter)
    cbar.set_label('Age (years)')

    ax.set_xlabel('Mileage (miles)')
    ax.set_ylabel('Price ($)')
    ax.set_title('Price vs Mileage (colored by Age)')

    # Add trend line
    z = np.polyfit(df['mileage'], df['price'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df['mileage'].min(), df['mileage'].max(), 100)
    ax.plot(x_line, p(x_line), 'r--', linewidth=2, label='Trend Line')
    ax.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_price_vs_age(df: pd.DataFrame, save_path: Optional[str] = None):
    """Plot price vs age with depreciation curve."""
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scatter plot
    axes[0].scatter(df['age'], df['price'], alpha=0.5, c='steelblue', s=30)
    axes[0].set_xlabel('Age (years)')
    axes[0].set_ylabel('Price ($)')
    axes[0].set_title('Price vs Age')

    # Average price by age
    age_prices = df.groupby('age')['price'].mean()
    axes[1].bar(age_prices.index, age_prices.values, color='steelblue', edgecolor='black')
    axes[1].set_xlabel('Age (years)')
    axes[1].set_ylabel('Average Price ($)')
    axes[1].set_title('Average Price by Age')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_price_by_fuel_type(df: pd.DataFrame, save_path: Optional[str] = None):
    """Plot price distribution by fuel type."""
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Box plot
    fuel_order = df.groupby('fuel_type')['price'].median().sort_values().index
    df_ordered = df.copy()
    df_ordered['fuel_type'] = pd.Categorical(df_ordered['fuel_type'],
                                              categories=fuel_order, ordered=True)

    colors = {'Petrol': '#3498db', 'Diesel': '#e74c3c', 'Hybrid': '#2ecc71',
              'Electric': '#9b59b6', 'CNG': '#f39c12'}
    bp = axes[0].boxplot([df[df['fuel_type'] == ft]['price'] for ft in fuel_order],
                          labels=fuel_order, patch_artist=True)
    for patch, ft in zip(bp['boxes'], fuel_order):
        patch.set_facecolor(colors[ft])
    axes[0].set_xlabel('Fuel Type')
    axes[0].set_ylabel('Price ($)')
    axes[0].set_title('Price Distribution by Fuel Type')

    # Count plot
    fuel_counts = df['fuel_type'].value_counts()
    axes[1].bar(fuel_counts.index, fuel_counts.values,
                color=[colors[ft] for ft in fuel_counts.index], edgecolor='black')
    axes[1].set_xlabel('Fuel Type')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Number of Cars by Fuel Type')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_correlation_matrix(df: pd.DataFrame, save_path: Optional[str] = None):
    """Plot correlation matrix of numerical features."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    numerical_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numerical_cols].corr()

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, ax=ax, square=True, linewidths=0.5)

    ax.set_title('Correlation Matrix of Numerical Features')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_price_by_body_type(df: pd.DataFrame, save_path: Optional[str] = None):
    """Plot price by body type."""
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Violin plot
    body_order = df.groupby('body_type')['price'].median().sort_values().index
    positions = range(len(body_order))

    parts = axes[0].violinplot([df[df['body_type'] == bt]['price'] for bt in body_order],
                               positions=positions, showmeans=True, showmedians=True)
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(body_order, rotation=45, ha='right')
    axes[0].set_xlabel('Body Type')
    axes[0].set_ylabel('Price ($)')
    axes[0].set_title('Price Distribution by Body Type')

    # Average price bar chart
    body_avg = df.groupby('body_type')['price'].mean().sort_values(ascending=True)
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(body_avg)))
    axes[1].barh(body_avg.index, body_avg.values, color=colors, edgecolor='black')
    axes[1].set_xlabel('Average Price ($)')
    axes[1].set_ylabel('Body Type')
    axes[1].set_title('Average Price by Body Type')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_transmission_analysis(df: pd.DataFrame, save_path: Optional[str] = None):
    """Plot transmission type analysis."""
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Price by transmission
    trans_prices = df.groupby('transmission')['price'].agg(['mean', 'median', 'std'])
    x = range(len(trans_prices))
    width = 0.35

    axes[0].bar([i - width/2 for i in x], trans_prices['mean'], width,
                label='Mean', color='steelblue', edgecolor='black')
    axes[0].bar([i + width/2 for i in x], trans_prices['median'], width,
                label='Median', color='coral', edgecolor='black')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(trans_prices.index)
    axes[0].set_xlabel('Transmission Type')
    axes[0].set_ylabel('Price ($)')
    axes[0].set_title('Price Statistics by Transmission Type')
    axes[0].legend()

    # Transmission distribution
    trans_counts = df['transmission'].value_counts()
    axes[1].pie(trans_counts, labels=trans_counts.index, autopct='%1.1f%%',
                colors=['#3498db', '#e74c3c', '#2ecc71'], startangle=90)
    axes[1].set_title('Distribution of Transmission Types')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_engine_size_analysis(df: pd.DataFrame, save_path: Optional[str] = None):
    """Plot engine size analysis."""
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Engine size vs price
    scatter = axes[0].scatter(df['engine_size'], df['price'], alpha=0.5,
                               c=df['body_type'].astype('category').cat.codes,
                               cmap='tab10', s=30)
    axes[0].set_xlabel('Engine Size (L)')
    axes[0].set_ylabel('Price ($)')
    axes[0].set_title('Price vs Engine Size')

    # Engine size distribution
    axes[1].hist(df['engine_size'], bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    axes[1].set_xlabel('Engine Size (L)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Engine Size')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def generate_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Generate summary statistics for the dataset."""
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    summary = df[numerical_cols].describe().T
    summary['skewness'] = df[numerical_cols].skew()
    summary['kurtosis'] = df[numerical_cols].kurtosis()
    return summary


def run_full_eda(df: pd.DataFrame, save_dir: Optional[str] = None):
    """Run complete EDA and generate all visualizations."""
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS - USED CAR DATASET")
    print("=" * 60)

    print("\n1. DATASET OVERVIEW")
    print("-" * 40)
    print(f"Total records: {len(df):,}")
    print(f"Features: {len(df.columns)}")
    print(f"\nColumn types:\n{df.dtypes}")

    print("\n2. MISSING VALUES")
    print("-" * 40)
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("No missing values found!")
    else:
        print(missing[missing > 0])

    print("\n3. SUMMARY STATISTICS")
    print("-" * 40)
    print(generate_summary_statistics(df))

    print("\n4. CATEGORICAL FEATURES")
    print("-" * 40)
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        print(f"\n{col}:")
        print(df[col].value_counts())

    print("\n5. GENERATING VISUALIZATIONS")
    print("-" * 40)

    save_prefix = save_dir + "/" if save_dir else None

    print("Plotting price distribution...")
    plot_price_distribution(df, f"{save_prefix}price_distribution.png" if save_prefix else None)

    print("Plotting price by brand...")
    plot_price_by_brand(df, f"{save_prefix}price_by_brand.png" if save_prefix else None)

    print("Plotting price vs mileage...")
    plot_price_vs_mileage(df, f"{save_prefix}price_vs_mileage.png" if save_prefix else None)

    print("Plotting price vs age...")
    plot_price_vs_age(df, f"{save_prefix}price_vs_age.png" if save_prefix else None)

    print("Plotting price by fuel type...")
    plot_price_by_fuel_type(df, f"{save_prefix}price_by_fuel_type.png" if save_prefix else None)

    print("Plotting correlation matrix...")
    plot_correlation_matrix(df, f"{save_prefix}correlation_matrix.png" if save_prefix else None)

    print("Plotting price by body type...")
    plot_price_by_body_type(df, f"{save_prefix}price_by_body_type.png" if save_prefix else None)

    print("Plotting transmission analysis...")
    plot_transmission_analysis(df, f"{save_prefix}transmission_analysis.png" if save_prefix else None)

    print("Plotting engine size analysis...")
    plot_engine_size_analysis(df, f"{save_prefix}engine_size_analysis.png" if save_prefix else None)

    print("\nEDA Complete!")


if __name__ == "__main__":
    df = pd.read_csv('data/used_cars.csv')
    run_full_eda(df, save_dir='visualizations')
