import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from matplotlib import pyplot as plt

class SimpleRandomForest:
    def __init__(self, n_estimators: int = 10, max_depth: int = None, random_state: int = None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y) -> None:
        np.random.seed(self.random_state)
        self.trees = []

        for _ in range(self.n_estimators):
            indices = np.random.choice(len(X), len(X), replace=True)
            X_sample, y_sample = X[indices], y[indices]

            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X) -> float:
        predictions = np.array([tree.predict(X) for tree in self.trees])
        return np.mean(predictions, axis=0)

def custom_learn(df: pd.DataFrame) -> None:
    X = df[['Year', 'Power', 'Mileage']].values
    y = df['Price'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    custom_rf = SimpleRandomForest(n_estimators=20, max_depth=10, random_state=42)
    custom_rf.fit(X_train_scaled, y_train)
    y_pred = custom_rf.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f'Custom Random Forest Mean Squared Error: {mse:.2f}')
    print(f'Custom Random Forest Mean Absolute Error: {mae:.2f}')
    print(f'Custom Random Forest R^2 Score: {r2:.2f}')

    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, color='sienna', alpha=0.7)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
    plt.xlabel('True Prices')
    plt.ylabel('Predicted Prices')
    plt.title('Custom Random Forest Model')
    plt.savefig('graphics/custom_random_forest_baseline.png', format='png', dpi=300)
    plt.close()


def custom_learn_with_2dhist(df: pd.DataFrame) -> None:
    X = df[['Year', 'Power', 'Mileage']].values
    y = df['Price'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    custom_rf = SimpleRandomForest(n_estimators=20, max_depth=10, random_state=42)
    custom_rf.fit(X_train_scaled, y_train)
    y_pred = custom_rf.predict(X_test_scaled)

    plt.figure(figsize=(10, 6))
    plt.hist2d(y_test, y_pred, bins=(30, 30), cmap='viridis')
    plt.colorbar(label='Count')
    plt.xlabel('True Values')
    plt.ylabel('Predicted Values')
    plt.title('2D Histogram of True vs Predicted Prices')
    plt.grid(True, alpha=0.3)
    plt.savefig('graphics/2dhist_true_vs_predicted.png', format='png', dpi=300)
    plt.close()

