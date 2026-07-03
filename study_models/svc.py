import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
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
n_samples = 300
x1 = np.random.uniform(-3,3,n_samples)
x2 = np.sin(2 * x1) + np.random.randn(n_samples) * 0.5
X = np.column_stack([x1,x2])
y = (x1**2 + np.random.randn(n_samples)*0.3 > np.sin(2 * x1) + 0.5).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)



svc_0 = SVC(kernel='rbf')
svc_0.fit(X_train_scaled, y_train)
y_pred_0 = svc_0.predict(X_test_scaled)


param_grid_svc = {
    'C' : [0.001, 0.01, 0.1, 1.0, 10],
    'gamma': ['scale', 'auto'],
    'tol': [1e-3,1e-4],
    'max_iter': [-1, 5000, 10000, 15000],
    'decision_function_shape': ['ovo', 'ovr']
}

svc = SVC(kernel='rbf')
grid = GridSearchCV(svc, param_grid_svc, cv=5, scoring = 'f1')
grid.fit(X_train_scaled, y_train)

best_svc = grid.best_estimator_
y_pred = best_svc.predict(X_test_scaled)

resume_model('SVC без подбора гиперпараметров (svc_0)', y_test, y_pred_0, model=svc_0)
resume_model('SVC с подбором гиперпараметров (svc)', y_test, y_pred, grid = grid)


'''
В этом примере есть синтетический датасет (с нелинейной границей)
Надо предсказать болен ли человек
0 - здоров, 1 - болен
То есть надо улучшать recall '1' и минимизировать FN.
Но если я ищу в гриде по лучшему  'recall', то модель делает присваивает всему класс 1.
Поэтому я ищу в гриде по лучшему 'f1' (баланс precision и recall)
 
C - сила регуляризации:
    маленькое C → широкая маржа, больше ошибок, но лучше обобщение
    большое C → старается идеально разделить данные (риск переобучения)

kernel - тип ядра:
    'linear' — линейная граница
    'rbf' — нелинейная (по умолчанию, самая популярная)
    'poly' — полиномиальная
    'sigmoid' — похожа на нейронную активацию

gamma - влияние одного объекта:
    'scale' (по умолчанию) — автоматически
    'auto' — 1 / n_features
    маленький gamma → гладкая граница
    большой gamma → сложная, "рваная" граница

degree - степень полинома (используется только при kernel='poly')

coef0 - свободный член в kernel (важен для poly и sigmoid)

class_weight - баланс классов:
    None — без учета дисбаланса
    'balanced' — автоматически компенсирует редкие классы

probability - если True, позволяет использовать predict_proba (но замедляет обучение)

shrinking - эвристика ускорения оптимизации (обычно True)

tol - точность остановки оптимизации

max_iter - максимум итераций (если -1 - без ограничения)

'''