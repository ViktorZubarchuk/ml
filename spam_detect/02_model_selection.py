import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from utils import calc_metrics, train_pred_model, train_pred_grid, print_results, models_comparison

np.random.seed(42)

df = pd.read_csv('dataset.csv', usecols=[0, 1])

X = df['message']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

vectorizer = TfidfVectorizer(max_features=2000, stop_words='english', min_df=2, max_df=0.8)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)  

models = {
    'LogisticRegression': {
        'model': LogisticRegression(class_weight='balanced', solver='saga', random_state=42),
        'params':{
            'model__max_iter':[100000],
            'model__penalty': ['l1','l2', 'elasticnet'],
            'model__C': np.logspace(-2, 2, 5),        
            }
    },
    'SVC': {
        'model': SVC(class_weight='balanced', random_state=42),
        'params':{
            'model__max_iter':[100000],
            "model__kernel": ['linear', 'rbf'],
            'model__C': np.logspace(-2, 2, 5),
            'model__gamma': np.logspace(-2, 0, 3)
        }
    },
    'KNeighborsClassifier': {
        'model': KNeighborsClassifier(),
        'params':{
            "model__n_neighbors": [5, 21, 36, 51],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]
        }
    },
    'DecisionTreeClassifier':{
        'model': DecisionTreeClassifier(),
        'params': {
            "model__max_depth": [5, 25, 50],
            "model__min_samples_split": [5, 25, 50],
            "model__min_samples_leaf": [1, 8, 15, 25],
            'model__splitter': ['best', 'random']
        }
    }
    # 'RandomForestClassifier':{
    #     'model': RandomForestClassifier(class_weight='balanced', random_state=42),
    #     'params': {
    #         "model__n_estimators": [400],
    #         "model__max_depth": [15, 20, 22],
    #         "model__min_samples_split": [2, 4, 6],
    #         "model__min_samples_leaf": [1, 2, 3],
    #         "model__max_features": ["log2"]
    #     }
    # },
    # 'GradientBoostingClassifier':{
    #     'model': GradientBoostingClassifier(random_state=42),
    #     'params': {
    #         "model__n_estimators": [100, 150, 200],
    #         "model__learning_rate": [0.08, 0.1, 0.12],
    #         "model__max_depth": [3],
    #         "model__max_features": ["log2"]
    #     }
    # }
}

results = {}

for model_name, config in models.items():
    # pipe = ImbPipeline([
    #     ('smote', SMOTE(random_state=42)),
    #     ('model', config['model'])
    # ])

    pipe = Pipeline([
        ('model', config['model'])
    ])

    y_pred_train, y_pred_test, params = train_pred_model(pipe, X_train_vec, X_test_vec, y_train)

    accuracy_train, f1_train, class_rep_train, conf_mat_train = calc_metrics(y_train, y_pred_train)
    accuracy_test, f1_test, class_rep_test, conf_mat_test = calc_metrics(y_test, y_pred_test)
    results[model_name] = {
        'accuracy_train': accuracy_train,
        'f1_train': f1_train,
        'class_rep_train': class_rep_train,
        'conf_mat_train': conf_mat_train,
        'accuracy_test': accuracy_test,
        'f1_test': f1_test,
        'class_rep_test': class_rep_test,
        'conf_mat_test': conf_mat_test,
        'params': params
    }

    grid = GridSearchCV(pipe, config['params'], scoring='f1', n_jobs=4, cv=5)
    y_grid_pred_train, y_grid_pred_test, params_grid, grid_best_score, grid_obj = train_pred_grid(grid, X_train_vec, X_test_vec, y_train)
    accuracy_grid_train, f1_grid_train, class_rep_grid_train, conf_mat_grid_train = calc_metrics(y_train, y_grid_pred_train)
    accuracy_grid_test, f1_grid_test, class_rep_grid_test, conf_mat_grid_test = calc_metrics(y_test, y_grid_pred_test)
    results[f'{model_name}(grid)'] = {
        'accuracy_train': accuracy_grid_train,
        'f1_train': f1_grid_train,
        'class_rep_train': class_rep_grid_train,
        'conf_mat_train': conf_mat_grid_train,
        'accuracy_test': accuracy_grid_test,
        'f1_test': f1_grid_test,
        'class_rep_test': class_rep_grid_test,
        'conf_mat_test': conf_mat_grid_test,
        'f1_cv': grid_best_score,
        'params': params_grid
    }

print_results(results)
best_model_name, best_f1 = models_comparison(results)

print(f"\n\nЛучшая модель: {best_model_name}")
print(f"Test F1: {best_f1:.3f}")
