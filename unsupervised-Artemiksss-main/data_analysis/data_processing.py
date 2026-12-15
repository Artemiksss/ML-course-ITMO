import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from data_analysis.graphics import Graphics
from data_analysis.preparation import data_preparation
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from data_analysis.my_simple_KMeans import SimpleKMeans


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


    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    silhouette_scores = []
    k_values = range(2, 11)

    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X_scaled)
        score = silhouette_score(X_scaled, kmeans.labels_)
        silhouette_scores.append(score)

    plt.plot(k_values, silhouette_scores, marker='o', color='mediumseagreen')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score for different k values')
    plt.savefig('graphics/score.png',
                format='png',
                dpi=300)
    plt.close()

    optimal_k = k_values[np.argmax(silhouette_scores)]
    print(f'Optimal number of clusters: {optimal_k}')

    kmeans = KMeans(n_clusters=optimal_k, random_state=42)
    kmeans.fit(X_scaled)

    df['Cluster'] = kmeans.labels_
    final_score = silhouette_score(X_scaled, kmeans.labels_)
    print(f'Final Silhouette Score: {final_score}')

    custom_kmeans = SimpleKMeans(n_clusters=optimal_k, max_iter=100)
    custom_kmeans.fit(X_scaled)
    df['CustomCluster'] = custom_kmeans.predict(X_scaled)

    custom_score = silhouette_score(X_scaled, df['CustomCluster'])
    print(f'Custom Model Silhouette Score: {custom_score}')


def main():
    file: str = 'data/cars_data.csv'
    default_df = read_data(file)
    graphics = Graphics(default_df)
    # graphics.draw_mileages()
    # graphics.draw_price()
    # graphics.draw_power()
    # graphics.draw_power_price()
    # graphics.draw_mileage_price()
    new_df = data_preparation(default_df)
    build_baseline(new_df, graphics)
    learn(new_df)





if '__main__' == __name__:
    main()
