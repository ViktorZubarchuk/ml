import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor  
from sklearn.ensemble import HistGradientBoostingRegressor
from utils import calc_metrics, train_pred_model, train_pred_grid, print_results, model_comparison
np.random.seed(42)

df = pd.read_csv("california_housing.csv")

X = df.drop(columns = ["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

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
            'model__alpha':[0.0075, 0.01, 0.125],
            'model__max_iter': [1000, 2000, 3000],
            'model__tol': [10e-5, 10e-4]
        }
    },
    'Ridge': {
        'model': Ridge(random_state=42),
        'param_grid': {
            'model__alpha':[0.0075, 0.01, 0.125],
            'model__max_iter': [1000, 2000, 3000],
            'model__tol': [10e-5, 10e-4]
        }
    },
    'ElasticNet': {
        'model': ElasticNet(random_state=42),
        'param_grid': {
            'model__alpha':[0.0075, 0.01, 0.125],
            'model__max_iter': [1000, 2000, 3000],
            'model__tol': [10e-5, 10e-4],
            'model__l1_ratio': [0.1, 0.5, 0.9]
        }
    },
    'SVR': {
        'model': SVR(),
        'param_grid':{
            "model__C": [10, 20, 30],
        }
    },
    'KNeighborsRegressor': {
        'model': KNeighborsRegressor(),
        'param_grid':{
            "model__n_neighbors": [5, 7, 9, 11, 13],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]  # Manhattan / Euclidean
        }
    },
    'DecisionTreeRegressor':{
        'model': DecisionTreeRegressor(random_state=42),
        'param_grid': {
            "model__max_depth": [10, 20],
            "model__min_samples_split": [16, 20],
            "model__min_samples_leaf": [8, 10, 12],
            "model__max_features": ['log2']
        }
    },
    'RandomForestRegressor':{
        'model': RandomForestRegressor(),
        'param_grid': {
            "model__n_estimators": [370, 400, 430],
            "model__max_depth": [18, 20],
            "model__min_samples_split": [6, 10, 14],
            "model__min_samples_leaf": [3, 5, 7],
            "model__max_features": ["log2"]
        }
    },
    'GradientBoostingRegressor':{
        'model': GradientBoostingRegressor(random_state = 42, validation_fraction=0.1, n_iter_no_change=10),
        'param_grid': {
            "model__n_estimators": [90, 100, 110],
            "model__learning_rate": [0.1],
            "model__max_depth": [10],
            "model__min_samples_split": [20],
            "model__min_samples_leaf": [8],
            "model__subsample": [1.0],
            "model__max_features": ["log2"],
        }
    },
    'HistGradientBoostingRegressor':{
        'model': HistGradientBoostingRegressor(random_state=42, early_stopping=True, n_iter_no_change=10, validation_fraction=0.1),
        'param_grid': {
            "model__max_iter": [180, 200, 220],
            "model__learning_rate": [0.09, 0.1, 0.11],
            "model__max_depth": [23, 25, 27],
            "model__min_samples_leaf": [33, 35, 37],
            "model__l2_regularization": [0.5],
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
        ('scaler', StandardScaler()),
        ('model', model)
    ])

    y_pred, params = train_pred_model(pipe, X_train, X_test, y_train)
    r2, mae, mse = calc_metrics(y_test, y_pred)
    results[model_name] = {
        'r2': r2,
        'mae': mae,
        'mse': mse,
        'params': params
    }

    grid = GridSearchCV(pipe, param_grid, cv = 5, scoring = 'r2', n_jobs=4)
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
