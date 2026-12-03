import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_log_error,root_mean_squared_error, mean_absolute_error, make_scorer

def calc_metrics(y_test, y_pred):
    rmsle = round(root_mean_squared_log_error(y_test, y_pred), 2)
    rmse = round(root_mean_squared_error(y_test, y_pred), 2)
    mae = round(mean_absolute_error(y_test,y_pred), 2)
    return float(rmsle), float(rmse), float(mae)

def rmsle_clipped(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    return root_mean_squared_log_error(y_true, y_pred)

rmsle_scorer = make_scorer(
    score_func=rmsle_clipped,
    greater_is_better=False
)

def prep_df(df):
    fea = df['datetime']
    fea = pd.to_datetime(fea)

    df['hour'] = fea.dt.hour
    df['dayofweek'] = fea.dt.dayofweek
    df["month"] = fea.dt.month
    df.drop(columns = ['datetime'], inplace = True) 
    return df

def print_df_info(df, target: str):
    print("ОСНОВНАЯ ИНФОРМАЦИЯ О ДАТАСЕТЕ")

    print("\n1. Первые 5 строк:")
    print(df.head())

    print("\n2. Размер датасета:")
    print(f"Строк: {df.shape[0]}")
    print(f"Столбцов: {df.shape[1]}")

    print("\n3. Названия столбцов:")
    print(df.columns.tolist())

    print("\n4. Общая информация:")
    df.info()

    print("\n5. Статистическое описание:")
    print(df.describe())

    print("\n6. Количество пропущенных значений:")
    print(df.isnull().sum())

    print("\n7. Информация о целевой переменной:")
    print(f"Название: {target}")
    print(f"Минимум: {df[target].min():.3f}")
    print(f"Максимум: {df[target].max():.3f}")
    print(f"Среднее: {df[target].mean():.3f}")
    print(f"Медиана: {df[target].median():.3f}")
    print(f"Стандартное отклонение: {df[target].std():.3f}")