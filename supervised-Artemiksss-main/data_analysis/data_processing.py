import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from data_analysis.graphics import Graphics
from data_analysis.preparation import data_preparation
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from simpleRandomForest import custom_learn, custom_learn_with_2dhist



def read_data(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)

def build_baseline(df: pd.DataFrame, graphics: Graphics) -> None:
    X: pd.DataFrame = df[['Year', 'Power', 'Mileage']]
    y: pd.Series = df['Price']
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    baseline_model: LinearRegression = LinearRegression()
    baseline_model.fit(X_train, y_train)
    y_pred: np.ndarray = baseline_model.predict(X_test)
    mse: float = mean_squared_error(y_test, y_pred)
    mae: float = mean_absolute_error(y_test, y_pred)
    print(f'Baseline Model Mean Squared Error: {mse:.2f}')
    print(f'Baseline Model Mean Absolute Error: {mae:.2f}')
    graphics.draw_baseline(y_test, y_pred, y)


def learn(df: pd.DataFrame) -> None:
    X = df[['Year', 'Power', 'Mileage']]
    y = df['Price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    rf_model = RandomForestRegressor(random_state=42)

    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10]
    }
    grid_search = GridSearchCV(estimator=rf_model, param_grid=param_grid, cv=3, scoring='neg_mean_squared_error')
    grid_search.fit(X_train_scaled, y_train)

    best_rf_model = grid_search.best_estimator_

    y_pred = best_rf_model.predict(X_test_scaled)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f'Random Forest Model Mean Squared Error: {mse:.2f}')
    print(f'Random Forest Model Mean Absolute Error: {mae:.2f}')
    print(f'Random Forest Model R^2 Score: {r2:.2f}')

    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, color='sienna', alpha=0.7)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
    plt.xlabel('True Prices')
    plt.ylabel('Predicted Prices')
    plt.title('Random Forest Model')
    plt.savefig('graphics/random_forest_baseline.png', format='png', dpi=300)
    plt.close()


def main():
    file: str = 'data/cars_data.csv'
    default_df = read_data(file)
    graphics = Graphics(default_df)
    graphics.draw_mileages()
    graphics.draw_price()
    graphics.draw_power()
    graphics.draw_power_price()
    graphics.draw_mileage_price()
    new_df = data_preparation(default_df)
    build_baseline(new_df, graphics)
    learn(new_df)
    custom_learn(new_df)
    custom_learn_with_2dhist(new_df)





if '__main__' == __name__:
    main()
