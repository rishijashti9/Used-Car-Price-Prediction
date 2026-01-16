"""
Generate synthetic used car dataset for price prediction.
"""

import pandas as pd
import numpy as np
from datetime import datetime

np.random.seed(42)


def generate_used_car_dataset(n_samples: int = 5000) -> pd.DataFrame:
    """
    Generate a realistic synthetic used car dataset.

    Parameters:
        n_samples: Number of car records to generate

    Returns:
        DataFrame with used car features and prices
    """
    # Car brands with their base price multipliers
    brands = {
        'Toyota': 1.0,
        'Honda': 0.95,
        'Ford': 0.85,
        'Chevrolet': 0.80,
        'BMW': 1.5,
        'Mercedes': 1.6,
        'Audi': 1.45,
        'Hyundai': 0.75,
        'Nissan': 0.85,
        'Volkswagen': 0.90,
        'Kia': 0.70,
        'Mazda': 0.88,
        'Subaru': 0.92,
        'Lexus': 1.35,
        'Jeep': 0.95
    }

    # Fuel types with price adjustments
    fuel_types = {
        'Petrol': 1.0,
        'Diesel': 1.05,
        'Hybrid': 1.15,
        'Electric': 1.25,
        'CNG': 0.85
    }

    # Transmission types
    transmissions = {
        'Manual': 0.95,
        'Automatic': 1.05,
        'CVT': 1.02
    }

    # Body types with base prices
    body_types = {
        'Sedan': 20000,
        'SUV': 28000,
        'Hatchback': 16000,
        'Coupe': 25000,
        'Wagon': 22000,
        'Convertible': 30000,
        'Pickup': 32000,
        'Van': 26000
    }

    # Owner history
    owner_types = [1, 2, 3, 4]
    owner_weights = [0.4, 0.35, 0.18, 0.07]

    current_year = datetime.now().year

    data = []

    for _ in range(n_samples):
        # Select car attributes
        brand = np.random.choice(list(brands.keys()))
        fuel_type = np.random.choice(list(fuel_types.keys()),
                                      p=[0.45, 0.25, 0.15, 0.10, 0.05])
        transmission = np.random.choice(list(transmissions.keys()),
                                         p=[0.35, 0.50, 0.15])
        body_type = np.random.choice(list(body_types.keys()))

        # Generate year (2005-2024)
        year = np.random.randint(2005, 2025)
        age = current_year - year

        # Generate mileage based on age (average 12,000 miles/year with variance)
        avg_annual_mileage = np.random.normal(12000, 3000)
        mileage = max(1000, int(age * avg_annual_mileage + np.random.normal(0, 5000)))

        # Engine size (1.0 to 5.0 liters)
        if body_type in ['SUV', 'Pickup']:
            engine_size = round(np.random.uniform(2.0, 5.0), 1)
        elif body_type in ['Hatchback']:
            engine_size = round(np.random.uniform(1.0, 2.0), 1)
        else:
            engine_size = round(np.random.uniform(1.2, 3.5), 1)

        # Number of previous owners
        num_owners = np.random.choice(owner_types, p=owner_weights)

        # Seats
        if body_type in ['Van', 'SUV']:
            seats = np.random.choice([5, 7, 8], p=[0.3, 0.5, 0.2])
        elif body_type == 'Coupe':
            seats = np.random.choice([2, 4], p=[0.3, 0.7])
        else:
            seats = 5

        # Mileage per gallon (fuel efficiency)
        base_mpg = 30 - engine_size * 3
        if fuel_type == 'Electric':
            mpg = 0  # Use MPGe instead, but simplified here
        elif fuel_type == 'Hybrid':
            mpg = round(base_mpg * 1.4 + np.random.normal(0, 2), 1)
        elif fuel_type == 'Diesel':
            mpg = round(base_mpg * 1.15 + np.random.normal(0, 2), 1)
        else:
            mpg = round(base_mpg + np.random.normal(0, 2), 1)
        mpg = max(10, mpg)

        # Calculate base price
        base_price = body_types[body_type]

        # Apply brand multiplier
        price = base_price * brands[brand]

        # Apply fuel type multiplier
        price *= fuel_types[fuel_type]

        # Apply transmission multiplier
        price *= transmissions[transmission]

        # Engine size effect
        price *= (0.9 + engine_size * 0.1)

        # Depreciation based on age (exponential decay)
        depreciation = 0.85 ** age
        price *= depreciation

        # Mileage penalty (price drops with higher mileage)
        mileage_factor = max(0.3, 1 - (mileage / 300000))
        price *= mileage_factor

        # Owner history penalty
        owner_penalty = 1 - (num_owners - 1) * 0.05
        price *= owner_penalty

        # Add some random noise
        price *= np.random.uniform(0.9, 1.1)

        # Round to nearest 100
        price = round(price / 100) * 100
        price = max(1500, price)  # Minimum price

        data.append({
            'brand': brand,
            'model_year': year,
            'age': age,
            'mileage': mileage,
            'fuel_type': fuel_type,
            'transmission': transmission,
            'body_type': body_type,
            'engine_size': engine_size,
            'num_owners': num_owners,
            'seats': seats,
            'mpg': mpg,
            'price': price
        })

    df = pd.DataFrame(data)
    return df


def save_dataset(df: pd.DataFrame, filepath: str = 'data/used_cars.csv') -> None:
    """Save the dataset to a CSV file."""
    df.to_csv(filepath, index=False)
    print(f"Dataset saved to {filepath}")
    print(f"Shape: {df.shape}")
    print(f"\nColumn types:\n{df.dtypes}")
    print(f"\nSample data:\n{df.head()}")


if __name__ == "__main__":
    df = generate_used_car_dataset(5000)
    save_dataset(df)
