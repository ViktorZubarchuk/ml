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

# Основные признаки
income = np.random.randint(20, 151, n_samples)
debt = np.random.randint(0, 101, n_samples)
experience = np.random.randint(0, 31, n_samples)
credit = np.random.randint(10, 500, n_samples)

# Шум
married = np.random.randint(0, 2, n_samples)
car = np.random.randint(0, 2, n_samples)
region_risk = np.random.randint(0, 3, n_samples)
job_stability = np.random.randint(0, 2, n_samples)
noise = np.random.normal(0, 12, n_samples)

X = pd.DataFrame({
    'доход': income,
    'долг': debt,
    'стаж': experience,
    'кредит': credit,
    'женат': married,
    'авто': car,
    'регион': region_risk,
    'стабильность': job_stability
})

true_w = [1.4, -1.6, 0.9, 0.7, 0.0, 0.0, 0.2, 0.1]
y_score = X @ true_w + noise

# Нелинейность
y_score += np.where((X['доход'] > 110) & (X['долг'] < 25), 14, 0)
y_score += np.where((X['кредит'] < 100) & (X['доход'] > 120), 10, 0)
y_score -= np.where((X['долг'] > 80) & (X['стаж'] < 4), 13, 0)
y_score -= np.where((X['кредит'] > 380) & (X['доход'] < 75), 16, 0)

y_score += np.where(X['регион'] == 2, 5, -3)
y_score += np.where((X['авто'] == 1) & (X['долг'] > 60), -7, 2)
y_score += np.where((X['стабильность'] == 1) & (X['стаж'] > 10), 6, -2)

# Шум
y_score += np.random.normal(0, 8, n_samples)

threshold = np.percentile(y_score, 55)
y = (y_score >= threshold).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)



logreg_0 = LogisticRegression()
logreg_0.fit(X_train_scaled, y_train)
y_pred_logreg_0 = logreg_0.predict(X_test_scaled)



param_grid_logreg = [
    # l2
    {
        'penalty': ['l2'],
        'C': [0.001, 0.01, 0.1, 1, 100],
        'solver': ['lbfgs', 'newton-cg', 'newton-cholesky', 'sag'],
        'max_iter': [15000, 20000],
        'tol': [1e-5, 1e-4],
        'warm_start': [True, False]
    },

    # l1
    {
        'penalty': ['l1'],
        'C': [0.001, 0.01, 0.1, 1, 100],
        'solver': ['liblinear', 'saga'],
        'max_iter': [15000, 20000],
        'tol': [1e-5, 1e-4],
        'warm_start': [True, False]
    },

    # elasticnet
    {
        'penalty': ['elasticnet'],
        'C': [0.001, 0.01, 0.1, 1, 100],
        'solver': ['saga'],
        'l1_ratio': [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95],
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

resume_model('LogReg без подбора гиперпараметров (logreg_0)', y_test, y_pred_logreg_0, model=logreg_0)
resume_model('LogReg с подбором гиперпараметров (logreg)', y_test, y_pred, grid = grid)




'''
Синтетический датасет для бинарной классификации.

Задача — определить, будет ли одобрен кредит
0 — отказ, 1 — одобрение

Основная зависимость между признаками линейная, однако в данные добавлено
несколько небольших нелинейных зависимостей, имитирующих реальные правила
принятия решений банком.

Датасет хорошо подходит для logreg, а подбор гиперпараметров
через grid позволяет подобрать оптимальную регуляризацию и получить
небольшой прирост качества модели.



fit_intercept - добавляет свободный член (bias b). Если False, модель проходит через начало координат

penalty - тип регуляризации:
    'l1' — Lasso (обнуляет часть весов)
    'l2' — Ridge (уменьшает веса)
    'elasticnet' — комбинация l1 + l2
    None — без регуляризации

C - сила регуляризации (обратная alpha):
    меньше C → сильнее регуляризация → проще модель

solver - алгоритм оптимизации:
    'lbfgs' — быстрый и стабильный (только l2)
    'liblinear' — подходит для маленьких датасетов, поддерживает l1
    'saga' — универсальный, поддерживает l1 / l2 / elasticnet
    'newton-cg' — аналог lbfgs для некоторых задач

max_iter - максимальное число итераций оптимизации.
Увеличивайте, если модель не сходится (ConvergenceWarning)

tol - критерий остановки.
Меньше → точнее решение, но дольше обучение

class_weight - балансировка классов:
    None — обычное обучение
    'balanced' — автоматически компенсирует дисбаланс классов

warm_start - если True, использует предыдущее решение как стартовое.
Полезно при последовательных обучениях или GridSearch

multi_class - стратегия для многоклассовой задачи:
    'auto', 'ovr', 'multinomial'

'''