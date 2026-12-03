from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def calc_metrics(y_test, y_pred):
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    return r2, mae, mse

def train_pred_model(model, X_train, X_test, y_train):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    params = model.get_params()
    return y_pred, params

def train_pred_grid(grid, X_train, X_test, y_train):
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    params = grid.best_params_
    grid_best_score = grid.best_score_
    return y_pred, params, grid_best_score, grid
    
def print_results(results):
    for model_name, metrics in results.items():
        print(f"\n\n\n{model_name}")
        print(f"R2: {metrics['r2']:.3f}")
        print(f"MAE:  {metrics['mae']:.3f}")
        print(f"MSE: {metrics['mse']:.3f}")
        print(f"Params: {metrics['params']}")
        if 'grid_best_score' in metrics:
            print(f"Grid R2: {metrics['grid_best_score']:.3f}")

def model_comparison(best_r2, best_model_name, best_grid, r2, r2_grid, model_name, grid_obj):
    if max(r2, r2_grid) > best_r2:
        if r2_grid > r2:
            return r2_grid, f"{model_name} (grid)", grid_obj
        else:
            return r2, model_name, best_grid
    return best_r2, best_model_name, best_grid

def print_df_info(df):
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
    print(f"Название: target")
    print(f"Минимум: {df['target'].min():.3f}")
    print(f"Максимум: {df['target'].max():.3f}")
    print(f"Среднее: {df['target'].mean():.3f}")
    print(f"Медиана: {df['target'].median():.3f}")
    print(f"Стандартное отклонение: {df['target'].std():.3f}")