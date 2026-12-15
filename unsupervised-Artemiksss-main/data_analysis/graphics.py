import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
import numpy as np


class Graphics:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def draw_price(self) -> None:
        self.df['Price Group'] = pd.cut(self.df['Price'], range(1000000, 5000001, 100000))
        price_counts = self.df['Price Group'].value_counts().sort_index()
        mean_values = [(interval.left + interval.right) / 2 for interval in price_counts.index]
        mean_values_divided = [mean / 1000000 for mean in mean_values]
        plt.figure(figsize=(10, 6))
        price_counts.plot(kind='bar',
                          color='mediumseagreen',
                          edgecolor='black',
                          width=1.0)
        plt.title('Number of cars by price range')
        plt.xlabel('Price')
        plt.ylabel('Count')
        plt.xticks(ticks=range(len(mean_values_divided)),
                   labels=mean_values_divided,
                   rotation=45)
        plt.grid(axis='y')
        plt.savefig('graphics/price_histogram.png',
                    format='png',
                    dpi=300)
        plt.close()

    def draw_power(self) -> None:
        max_power, min_power = self.df['Power'].max(), self.df['Power'].min()
        self.df['Power Group'] = pd.cut(self.df['Power'], np.arange(min_power, max_power, 10))
        power_counts = self.df['Power Group'].value_counts().sort_index()
        mean_values_divided: list[int] = [int(mean) for mean in
                                          [(interval.left + interval.right) / 2 for interval in power_counts.index]]
        plt.figure(figsize=(10, 6))
        power_counts.plot(kind='bar',
                          color='mediumseagreen',
                          edgecolor='black',
                          width=1.0)
        plt.title('Number of cars by power range')
        plt.xlabel('Power')
        plt.ylabel('Count')
        plt.xticks(ticks=range(len(mean_values_divided)),
                   labels=mean_values_divided,
                   rotation=45,
                   size=8)
        plt.grid(axis='y')
        plt.savefig('graphics/power_histogram.png',
                    format='png',
                    dpi=300)
        plt.close()

    def draw_mileages(self) -> None:
        max_power, min_power = self.df['Mileage'].max(), self.df['Mileage'].min()
        self.df['Mileage Group'] = pd.cut(self.df['Mileage'], np.arange(min_power, max_power, 10000))
        mileages_counts = self.df['Mileage Group'].value_counts().sort_index()
        mean_values_divided: list[int] = [int(mean) for mean in
                                          [(interval.left + interval.right) / 2 for interval in mileages_counts.index]]
        plt.figure(figsize=(10, 6))
        mileages_counts.plot(kind='bar',
                             color='mediumseagreen',
                             edgecolor='black',
                             width=1.0)
        plt.title('Number of cars by mileage range')
        plt.xlabel('Mileages')
        plt.ylabel('Count')
        plt.xticks(ticks=range(len(mean_values_divided)),
                   labels=mean_values_divided,
                   rotation=45,
                   size=8)
        plt.grid(axis='y')
        plt.savefig('graphics/mileages_histogram.png',
                    format='png',
                    dpi=300)
        plt.close()

    def draw_power_price(self) -> None:
        self.df['Price'] = pd.to_numeric(self.df['Price'], errors='coerce')
        data = self.df.dropna(subset=['Price', 'Power'])
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=data, x='Power', y=np.log1p(data['Price']), color='mediumseagreen')
        plt.title('Scatter Plot of Car Price vs Power ')
        plt.xlabel('Power')
        plt.ylabel('Log(Price)')
        plt.savefig('graphics/price_power.png',
                    format='png',
                    dpi=300)
        plt.close()

    def draw_mileage_price(self) -> None:
        self.df['Price'] = pd.to_numeric(self.df['Price'], errors='coerce')
        data = self.df.dropna(subset=['Price', 'Mileage'])
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=data, x='Mileage', y=np.log1p(data['Price']), color='mediumseagreen')
        plt.title('Scatter Plot of Car Price vs Mileage ')
        plt.xlabel('Milage')
        plt.ylabel('Log(Price)')
        plt.savefig('graphics/price_mileages.png',
                    format='png',
                    dpi=300)
        plt.close()

    def draw_baseline(self, y_test: pd.Series, y_pred: np.ndarray, y: pd.Series) -> None:
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, y_pred, color='mediumseagreen')
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
        plt.xlabel('True Prices')
        plt.ylabel('Predicted Prices')
        plt.title('Baseline Model')
        plt.savefig('graphics/baseline.png',
                    format='png',
                    dpi=300)
        plt.close()