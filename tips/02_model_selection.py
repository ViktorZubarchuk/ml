import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler 
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from utils import calc_metrics, train_pred_model, train_pred_grid, print_results, model_comparison

np.random.seed(42)

tips = pd.read_csv("tips.csv")

y = tips["tip"]
X = tips.drop(columns = ["tip"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

num_pipe = Pipeline([
    ('scaler', StandardScaler())
])

cat_pipe = Pipeline([
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', num_pipe, num_cols),
    ('cat', cat_pipe, cat_cols)
])

models = {
    'LinearRegression': {
        'model': LinearRegression(),
        'param_grid': {
            'model__fit_intercept': [True, False]
        }
    },
    'Lasso': {
        'model': Lasso(random_state=42),
        'param_grid': {
            'model__alpha':[0.05, 0.1, 0.15],
            'model__max_iter': [700, 1000, 1300],
            'model__tol': [10e-5, 10e-4]
        }
    },
    'Ridge': {
        'model': Ridge(random_state=42),
        'param_grid': {
            'model__alpha':[5, 10, 15],
            'model__max_iter': [700, 1000, 1300],
            'model__tol': [10e-5, 10e-4]
        }
    },
    'ElasticNet': {
        'model': ElasticNet(random_state=42),
        'param_grid': {
            'model__alpha':[0.05, 0.1, 0.15],
            'model__max_iter': [700, 1000, 1300],
            'model__tol': [10e-5, 10e-4],
            'model__l1_ratio': [0.7, 0.8, 0.9]
        }
    },
    'SVR': {
        'model': SVR(),
        'param_grid':{
            "model__degree": [2, 3, 4],
            "model__max_iter": [700, 1000, 1200, -1],
            "model__C": [0.95, 1, 1.05],
        }
    },
    'KNeighborsRegressor': {
        'model': KNeighborsRegressor(),
        'param_grid':{
            "model__n_neighbors": [3, 5, 7],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]  # Manhattan / Euclidean
        }
    },
    'DecisionTreeRegressor':{
        'model': DecisionTreeRegressor(random_state=42),
        'param_grid': {
            "model__max_depth": [5, 7],
            "model__min_samples_split": [5, 6, 7],
            "model__min_samples_leaf": [9, 10, 11]
        }
    },
    'RandomForestRegressor':{
        'model': RandomForestRegressor(),
        'param_grid': {
            "model__n_estimators": [400, 500, 550],
            "model__max_depth": [8, 9, 10],
            "model__min_samples_split": [6, 7, 8],
            "model__min_samples_leaf": [8, 9, 10]
        }
    },
    'GradientBoostingRegressor':{
        'model': GradientBoostingRegressor(random_state = 42),
        'param_grid': {
            "model__n_estimators": [200, 300, 400],
            "model__learning_rate": [0.01, 0.07, 0.15],
            "model__max_depth": [4, 5],
            "model__min_samples_split": [8, 9],
            "model__min_samples_leaf": [2, 3],
            "model__subsample": [0.9]
        }
    },
    'HistGradientBoostingRegressor':{
        'model': HistGradientBoostingRegressor(random_state=42),
        'param_grid': {
            "model__max_iter": [450, 500, 600],
            "model__learning_rate": [0.03, 0.05, 0.07],
            "model__max_depth": [3, 4, 5],
            "model__min_samples_leaf": [25, 30, 35],
            "model__l2_regularization": [0, 0.1, 0.5, 1.0],
            "model__max_bins": [128]
        }
    }
}

results = {}
results_grid = {}
best_model_name = None
best_r2 = -np.inf
best_grid = None

for model_name, config in models.items():
    model = config['model']
    param_grid = config['param_grid']
    
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    y_pred, params = train_pred_model(pipe, X_train, X_test, y_train)
    r2, mae, mse = calc_metrics(y_test, y_pred)
    results[model_name] = {
        'r2': r2,
        'mae': mae,
        'mse': mse,
        'params': model.get_params()
    }

    grid = GridSearchCV(pipe, param_grid, cv=5,scoring="r2",n_jobs=-1)
    y_pred_grid, params_grid, grid_best_score, grid_obj = train_pred_grid(grid, X_train, X_test, y_train)
    r2_grid, mae_grid, mse_grid = calc_metrics(y_test, y_pred_grid)
    results_grid[f'{model_name}(grid)'] = {
        'r2': r2_grid,
        'mae': mae_grid,
        'mse': mse_grid,
        'params': params_grid,
        "grid_best_score": grid_best_score
    }
    best_r2, best_model_name, best_grid = model_comparison(best_r2, best_model_name, best_grid, r2, r2_grid, model_name, grid_obj)

print_results(results)
print_results(results_grid)

print(f"\n\nЛучшая модель: {best_model_name}")
print(f"TEST - R2: {best_r2:.3f}")

final_model = best_grid.best_estimator_
X_full = pd.concat([X_train, X_test])
y_full = pd.concat([y_train, y_test])

final_model.fit(X_full, y_full)

joblib.dump(final_model, 'best_model.pkl')

