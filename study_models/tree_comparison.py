import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, f1_score


def visualization_dataset(X, y):
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', s=15)
    plt.title("Синтетический датасет для KNN (вручную)")
    plt.show()

def print_aggregated_grid_results(grid, model_name):
    """
    Выводит для каждого гиперпараметра таблицу вида:
    param_xxx   mean   std
    где mean и std — среднее и стандартное отклонение f1_macro по всем комбинациям остальных параметров.
    """
    results_df = pd.DataFrame(grid.cv_results_)
    param_cols = [col for col in results_df.columns if col.startswith('param_')]
    
    print(f"\n\n\nАгрегированные результаты GridSearch для модели: {model_name}")
    
    for param in param_cols:
        param_name = param.replace('param_', '')
        agg = results_df.groupby(param)['mean_test_score'].agg(['mean', 'std']).reset_index()
        agg.columns = [param, 'f1_mean', 'f1_std']
        agg = agg.sort_values(param)
        print(f"\nРезультаты для {param_name}:")
        print(agg.to_string(index=False))

def calc_metrics(y_test, y_pred, y_proba):
    class_rep = classification_report(y_test, y_pred)
    acc_score = accuracy_score(y_test, y_pred)
    if len(np.unique(y_test)) == 2:
        roc_auc = roc_auc_score(y_test, y_proba[:, 1])
    else:
        roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")
    return class_rep, acc_score, roc_auc, f1

def print_results(results):
    for model_name, metrics in results.items():
        print(f"\n\n\n{model_name}")
        print(f"Accuracy: {metrics['accuracy']:.2f}")
        print(f"ROC-AUC:  {metrics['roc_auc']:.2f}")
        print(f"F1-score: {metrics['f1']:.2f}")
        print(metrics["classification_report"])
        print(f"Params: {metrics['params']}")
        if 'grid_best_score' in metrics:
            print(f"Grid f1_macro: {metrics['grid_best_score']:.2f}")

def train_pred_model(model, X_train, X_test, y_train):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    params = model.get_params()
    return y_pred, y_proba, params

def train_pred_grid(grid, X_train, X_test, y_train):
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)
    params = grid.best_params_
    grid_best_score = grid.best_score_
    return y_pred, y_proba, params, grid_best_score, grid
    

models = {
    "Decision Tree": {
        'model': DecisionTreeClassifier(),
        'param_grid': {
            'max_features': ['log2'],
            'max_depth': [5, 7, 10],
            'min_samples_split': [2, 3, 5],
            'min_samples_leaf': [1, 2],
            }
        },
    "Random Forest": {
        'model': RandomForestClassifier(),
        'param_grid': {
            'n_estimators': [200],
            'max_depth': [30],
            'max_features': ['log2'],
            'min_samples_split': [4, 6],
            'min_samples_leaf': [2, 3],
            }
        },
    "Gradient Boosting": {
        'model': GradientBoostingClassifier(),
        'param_grid': {
            'n_estimators': [100],
            'learning_rate': [0.2],
            'max_features': ['log2'],
            'max_depth': [3],
            'min_samples_split': [2, 3],
            'min_samples_leaf': [1, 2],
            }
        },
    "Hist Gradient Boosting": {
        'model': HistGradientBoostingClassifier(),
        'param_grid': {
                'max_iter': [70, 80],
                'learning_rate':[0.015, 0.02],
                'max_leaf_nodes': [36, 37],
                'min_samples_leaf': [22]
            }
        },
}
results = {}
results_grid = {}

np.random.seed(42)
n_samples = 3000
# 0 - внутреннее кольцо 
angle_0 = np.random.uniform(0, 3*np.pi, n_samples)
radius_0 = np.random.normal(loc=3, scale=1.0, size=n_samples)
x0 = np.c_[radius_0 * np.cos(angle_0), radius_0 * np.sin(angle_0)]
y0 = np.zeros(n_samples)
# 1 - среднее кольцо
angle_1 = np.random.uniform(0, 6*np.pi, n_samples)
radius_1 = np.random.normal(loc=6, scale=1.3, size=n_samples)
x1 = np.c_[radius_1 * np.cos(angle_1), radius_1 * np.sin(angle_1)]
y1 = np.ones(n_samples)
# 2 - внешнее кольцо
angle_2 = np.random.uniform(0, 9*np.pi, n_samples)
radius_2 = np.random.normal(loc=9, scale=2.0, size=n_samples)
x2 = np.c_[radius_2 * np.cos(angle_2), radius_2 * np.sin(angle_2)]
y2 = np.full(n_samples, 2)

X = np.vstack([x0, x1, x2])
y = np.hstack([y0, y1, y2])
noise0 = np.random.normal(0, 5, (len(X), 1))
noise1 = np.random.normal(0, 10, (len(X), 1))
noise2 = np.random.normal(0, 20, (len(X), 1))
X = np.hstack([X, noise0, noise1, noise2])
# Перемешивание
idx = np.random.permutation(len(X))
X = X[idx]
y = y[idx]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

for model_name, config in models.items():
    model = config['model']
    param_grid = config['param_grid']

    y_pred, y_proba, params = train_pred_model(model, X_train, X_test, y_train)
    class_rep, acc_score, roc_auc, f1 = calc_metrics(y_test, y_pred, y_proba)
    results[model_name] = {
        "accuracy": acc_score,
        "roc_auc": roc_auc,
        "f1": f1,
        "classification_report": class_rep,
        "params": params
    }

    grid = GridSearchCV(model, param_grid, cv = 5, scoring='f1_macro', n_jobs=-1)
    y_pred_grid, y_proba_grid, params_grid, grid_best_score, grid_obj = train_pred_grid(grid, X_train, X_test, y_train)
    class_rep_grid, acc_score_grid, roc_auc_grid, f1_grid = calc_metrics(y_test, y_pred_grid, y_proba_grid)
    results_grid[f'{model_name}(grid)'] = {
        "accuracy": acc_score_grid,
        "roc_auc": roc_auc_grid,
        "f1": f1_grid,
        "classification_report": class_rep_grid,
        "params": params_grid,
        "grid_best_score": grid_best_score
    }
    # print_aggregated_grid_results(grid_obj, model_name)

print_results(results)
print_results(results_grid)


'''
Decision Tree - дерево решений, которое последовательно делит пространство признаков по правилам if-else.
Строит разбиения так, чтобы максимально уменьшить неоднородность классов (Gini или entropy).
Хорошо работает на простых и интерпретируемых задачах, но склонно к переобучению, особенно на шумных данных.

Random Forest - ансамбль деревьев решений, обученных на случайных подвыборках данных и признаков (bagging).
Итоговое предсказание получается через усреднение (регрессия) или голосование (классификация).
Сильно снижает переобучение по сравнению с одиночным деревом и устойчив к шуму.

Gradient Boosting - ансамбль деревьев, где каждое новое дерево обучается на ошибках предыдущих (остатках).
Модели строятся последовательно и постепенно исправляют ошибки.
Очень высокая точность, но обучение медленнее и чувствителен к гиперпараметрам.

HistGradientBoosting - ускоренная версия градиентного бустинга, 
в которой признаки предварительно разбиваются на интервалы (bins).
Поиск разбиений происходит по гистограммам, а не по всем уникальным значениям признаков.
Это значительно ускоряет обучение и снижает использование памяти при сохранении высокого качества.



criterion - функция измерения качества разбиения в дереве (gini / entropy / squared_error).
Определяет, как выбирается лучший сплит.

max_depth - максимальная глубина дерева.
Ограничивает рост дерева и уменьшает переобучение.

min_samples_split - минимальное число объектов, необходимое для разделения узла.
Большие значения делают модель более консервативной.

min_samples_leaf - минимальное число объектов в листе.
Увеличение параметра делает модель более устойчивой к шуму.

max_features - число признаков, рассматриваемых при поиске лучшего разбиения.
Снижает переобучение и увеличивает разнообразие деревьев.

n_estimators - количество деревьев в ансамбле (Random Forest / Gradient Boosting).
Чем больше деревьев, тем выше качество, но дольше обучение.

learning_rate - шаг обучения в бустинге.
Маленькое значение делает обучение более стабильным, но требует больше деревьев.

max_leaf_nodes - максимальное число листьев в одном дереве (HistGradientBoosting).
Контролирует сложность модели более гибко, чем max_depth.

max_iter - количество итераций бустинга (число деревьев в HistGradientBoosting).
Чем больше, тем выше потенциальное качество, но дольше обучение.

n_jobs - количество потоков для параллельных вычислений.
Ускоряет обучение (особенно в Random Forest).



Вывод:
Для моих данных (3 класса, нелинейные зависимости + шумовые признаки):

HistGradientBoosting — лучший выбор, так как даёт высокое качество и быстро обучается за счёт биннинга признаков.

Gradient Boosting — почти такое же качество, но медленнее и менее масштабируемый.

Random Forest — стабильная модель, хорошо работает "из коробки", но уступает бустингу по качеству.

Decision Tree — самая слабая модель, сильно переобучается и плохо обобщает сложные зависимости.

Итог:
Ансамбли (особенно boosting) значительно превосходят одиночное дерево, 
а HistGradientBoosting даёт лучший баланс скорости и качества.
'''