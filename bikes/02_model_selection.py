import pandas as pd
import joblib
import numpy as np
from utils import *
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor  
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import TimeSeriesSplit

train_df = pd.read_csv('data/train.csv')

train_df = prep_df(train_df)

X = train_df.drop(columns = ['count', 'casual', 'registered'])
y = train_df['count']
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False) # shuffle=False т.к. данные отсортированы по времени

cat_features = ["season", "weather"]
num_features = [
    col for col in X.columns
    if col not in cat_features
]
models = {
    'LinearRegression': {
        'model': LinearRegression(n_jobs=-1),
        'param_grid': {
        }
    },
    'Lasso': {
        'model': Lasso(random_state=42),
        'param_grid': {
            'model__alpha': [0.2, 0.5, 0.8],
            'model__max_iter': [1000, 3000]
        }
    },
    'Ridge': {
        'model': Ridge(random_state=42),
        'param_grid': {
            'model__alpha': [0.2, 0.5, 0.8],
            'model__max_iter': [1000, 3000]
        }
    },
    'ElasticNet': {
        'model': ElasticNet(random_state=42),
        'param_grid': {
            'model__alpha': [0.2, 0.5, 0.8],
            'model__max_iter': [1000, 3000],
            'model__l1_ratio': [0.2, 0.5, 0.8]
        }
    },
    'SVR': {
        'model': SVR(),
        'param_grid':{
            "model__C": [0.01, 0.1, 1, 10],
        }
    },
    'KNeighborsRegressor': {
        'model': KNeighborsRegressor(),
        'param_grid':{
            "model__n_neighbors": [20, 40, 60, 80, 100],
            "model__weights": ['uniform'],
            "model__p": [1, 2]  # Manhattan / Euclidean
        }
    },
    'DecisionTreeRegressor':{
        'model': DecisionTreeRegressor(random_state=42),
        'param_grid': {
            "model__max_depth": [8, 9, 10],
            "model__min_samples_split": [8, 10, 12],
            "model__min_samples_leaf": [12, 15, 18],
            "model__max_features": ['log2']
        }
    },
    'RandomForestRegressor':{
        'model': RandomForestRegressor(random_state=42, n_jobs=1),
        'param_grid': {
            "model__n_estimators": [1000, 2000],
            "model__max_depth": [8, 10, 12],
            "model__min_samples_split": [8, 10, 12],
            "model__min_samples_leaf": [3, 5, 8, 10],
            "model__max_features": ['log2']
        }
    },
    'GradientBoostingRegressor':{
        'model': GradientBoostingRegressor(random_state = 42),
        'param_grid': {
            "model__n_estimators": [1000],
            "model__max_depth": [2, 3, 4, 5],
            'model__min_samples_leaf': [5, 8, 10],
            'model__min_samples_split': [15, 20, 25],
            "model__max_features": ['log2'],
            'model__learning_rate': [0.03, 0.05, 0.08],
            "model__subsample": [0.5, 0.8]
        }
    },
    'HistGradientBoostingRegressor':{
        'model': HistGradientBoostingRegressor(random_state=42),
        'param_grid': {
            "model__max_iter": [1000, 2000, 3000],
            'model__max_depth': [6, 8, 10, 12],
            'model__min_samples_leaf': [5, 7, 10],
            'model__learning_rate': [0.001, 0.01, 0.03, 0.05],
            'model__l2_regularization': [0.1, 0.3, 0.5],
        }
    }
}

results = {}
grid_best_models = {}

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown="ignore"), cat_features),
    ('num', StandardScaler(), num_features)
])
tscv = TimeSeriesSplit(n_splits=5)

for model_name, config in models.items():
    model = config['model']
    param_grid = config['param_grid']
    
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    # Baseline
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_val).clip(min=0)
    rmsle_base, rmse_base, mae_base = calc_metrics(y_val, y_pred)

    # Grid Search
    grid = GridSearchCV(pipe, param_grid=param_grid, cv = tscv, scoring=rmsle_scorer, n_jobs=-1)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    best_score = grid.best_score_
    best_params = grid.best_params_
    grid_best_models[model_name] = best_model

    # Train metrics
    y_pred_train = best_model.predict(X_train).clip(min=0)
    rmsle_train, rmse_train, mae_train = calc_metrics(y_train, y_pred_train)

    # Validation metrics
    y_pred_grid = grid.predict(X_val).clip(min=0)
    rmsle_val, rmse_val, mae_val = calc_metrics(y_val, y_pred_grid)

    results[model_name] = {
        "Baseline RMSLE": rmsle_base,
        "Train RMSLE": rmsle_train,
        "CV RMSLE": -grid.best_score_,
        "Validation RMSLE": rmsle_val,
        "Validation RMSE": rmse_val,
        "Validation MAE": mae_val,
        "Best Params": best_params
    }

results_df = pd.DataFrame(results).T
results_df = results_df.sort_values("Validation RMSLE")
results_df.to_excel("results.xlsx")

joblib.dump(grid_best_models, "grid_best_models.joblib")

top3_models = results_df.nsmallest(3, 'Validation RMSLE')
top3_models.to_excel("top3_models.xlsx")
print(top3_models)
