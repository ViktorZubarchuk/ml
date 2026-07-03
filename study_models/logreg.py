import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

def print_metrics(y_test, y_pred):
    class_rep = classification_report(y_test, y_pred)
    acc_score = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred)
    print(f'classification_report:\n{class_rep}')
    print(f'accuracy_score = {acc_score:.2f}')
    print(f'roc_auc_score = {roc_auc:.2f}\n')

def resume_model(name, y_test, y_pred, model = None, grid = None):
    print(f'\n\n{name}')
    print_metrics(y_test, y_pred)
    if 'без подбора' not in name:
        print(f'grid best accuracy_score = {grid.best_score_:.2f}')
        print(f'grid best params = {grid.best_params_}')
    elif 'без подбора' in name:
        print(f'params = {model.get_params()}')

np.random.seed(42)
n_samples = 1000
repetitor_prep = np.random.randint(0, 6, n_samples)
self_perp = np.random.randint(0, 6, n_samples)
age = np.random.randint(18, 23, n_samples)
true_w = np.array([3.0, 2.0, 1.0, 0.0, 0.0])  # репетитор важнее чем сам, возраст еще менее важен
true_b = 1.0
noise = np.random.normal(0, 2, n_samples) 

X = pd.DataFrame({
    'репетитор': repetitor_prep,
    'сам': self_perp,
    'возраст': age
})
# Шумовые признаки (не влияют на y)
X['пол'] = np.random.randint(0, 2, n_samples)
X['спорт'] = np.random.randint(0, 2, n_samples)

y_score = X @ true_w + true_b + noise
y = (y_score >= (max(y_score)+min(y_score))/2.2 ).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)



logreg_0 = LogisticRegression()
logreg_0.fit(X_train_scaled, y_train)
y_pred_logreg_0 = logreg_0.predict(X_test_scaled)



param_grid_logreg = [
    # L2 модели
    {
        'penalty': ['l2'],
        'C': [0.001, 0.01, 0.1, 1, 100],
        'solver': ['lbfgs', 'newton-cg', 'newton-cholesky', 'sag'],
        'max_iter': [15000, 20000],
        'tol': [1e-5, 1e-4],
        'warm_start': [True, False]
    },

    # L1 модели
    {
        'penalty': ['l1'],
        'C': [0.001, 0.01, 0.1, 1, 100],
        'solver': ['liblinear', 'saga'],
        'max_iter': [15000, 20000],
        'tol': [1e-5, 1e-4],
        'warm_start': [True, False]
    },

    # ElasticNet (самый “умный” вариант)
    {
        'penalty': ['elasticnet'],
        'C': [0.001, 0.01, 0.1, 1, 100],
        'solver': ['saga'],
        'l1_ratio': [0.5, 0.6, 0.7, 0.8, 0.9],
        'max_iter': [15000, 20000],
        'tol': [1e-5, 1e-4],
        'warm_start': [True, False]
    },

    # Без регуляризации
    {
        'penalty': [None],
        'solver': ['lbfgs', 'newton-cg', 'sag', 'saga'],
        'max_iter': [15000, 20000],
        'tol': [1e-5, 1e-4]
    }
]

logreg = LogisticRegression()
grid = GridSearchCV(logreg, param_grid_logreg, cv = 5, scoring = 'accuracy')
grid.fit(X_train_scaled, y_train)

best_logreg = grid.best_estimator_
y_pred = best_logreg.predict(X_test_scaled)

resume_model('LogReg без подбора гиперпараметров (svc_0)', y_test, y_pred_logreg_0, model=logreg_0)
resume_model('LogReg с подбором гиперпараметров (svc)', y_test, y_pred, grid = grid)




