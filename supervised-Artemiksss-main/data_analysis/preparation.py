import pandas as pd
from pandas import DataFrame


def data_preparation(old_data: DataFrame) -> DataFrame:
    old_data.fillna(old_data.select_dtypes(include='number').mean(), inplace=True)

    categorical_columns = old_data.select_dtypes(include='object').columns
    for column in categorical_columns:
        old_data[column].fillna(old_data[column].mode()[0], inplace=True)

    def remove_outliers(df: DataFrame, col: str) -> DataFrame:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df = df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]
        return df

    numeric_columns = ['Price', 'Power', 'Mileage', 'Generation assessment', 'Expenditure']
    for column in numeric_columns:
        old_data = remove_outliers(old_data, column)

    return pd.get_dummies(old_data, columns=['Transmission', 'Color', 'Rudder', 'Engine'], drop_first=True)
