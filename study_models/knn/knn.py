import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from utils import visualization_dataset, calc_metrics, train_pred_model, train_pred_grid, print_results

np.random.seed(42)
n_samples = 2000
# 0 — круг в центре
x0 = np.random.normal(loc=0, scale=1.7, size=(n_samples, 2))
y0 = np.zeros(n_samples)
# 1 — кольцо вокруг круга в центре
angle = np.random.uniform(0, 2*np.pi, n_samples)
radius = np.random.normal(loc=5, scale=1.4, size=n_samples)
x1 = np.c_[radius * np.cos(angle), radius * np.sin(angle)]
y1 = np.ones(n_samples)
X = np.vstack([x0, x1])
y = np.hstack([y0, y1])
noise1 = np.random.normal(0, 5, (len(X), 1))
noise2 = np.random.normal(0, 20, (len(X), 1))
X = np.hstack([X, noise1, noise2])
# Перемешивание
idx = np.random.permutation(len(X))
X = X[idx]
y = y[idx]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    'KNeighborsClassifier': {
        'model': KNeighborsClassifier(),
        'param_grid': {
            'model__n_neighbors': range(3, 31, 2),
            'model__weights': ['uniform', 'distance'],
            'model__metric': ['euclidean', 'manhattan', 'minkowski']
        }
    }    
}

results = {}
results_grid = {}

for model_name, config in models.items():
    model = config['model']
    param_grid = config['param_grid']
    
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])

    y_pred, y_proba, params = train_pred_model(pipe, X_train, X_test, y_train)
    f1, acc_score, roc_auc, class_rep = calc_metrics(y_test, y_pred, y_proba)
    results[model_name] = {
        'f1': f1,
        'acc_score': acc_score,
        'roc_auc':roc_auc,
        'class_rep': class_rep,
        'params': params
    }

    grid = GridSearchCV(pipe, param_grid, cv = 5, n_jobs = 4, scoring='f1')
    y_pred_grid, y_proba_grid, params_grid, grid_best_score, grid_obj = train_pred_grid(grid, X_train, X_test, y_train)
    f1, acc_score_grid, roc_auc_grid, class_rep_grid = calc_metrics(y_test, y_pred_grid, y_proba_grid)
    results_grid[f'{model_name}(grid)'] = {
        'f1': f1,
        'acc_score': acc_score_grid,
        'roc_auc':roc_auc_grid,
        'class_rep': class_rep_grid,
        'params': params_grid,
        'grid_best_score': grid_best_score
    }

print_results(results)
print_results(results_grid) 

'''
KNN — алгоритм классификации ближайших соседей
Классифицирует объект по классам его ближайших соседей. Хорошо работает для нелинейных данных,
но чувствителен к масштабу признаков, поэтому обычно используется вместе со StandardScaler.


n_neighbors — количество ближайших соседей, участвующих в классификации

weights — способ учета соседей:
'uniform' — все соседи имеют одинаковый вес;
'distance' — чем ближе сосед, тем больше его влияние

metric — метрика вычисления расстояния между объектами:
'euclidean' — евклидово расстояние;
'manhattan' — манхэттенское расстояние;
'minkowski' — обобщенная метрика (включает Euclidean и Manhattan)

n_neighbors — количество ближайших соседей, участвующих в классификации

weights — способ учета соседей:
'uniform' — все соседи имеют одинаковый вес;
'distance' — чем ближе сосед, тем больше его влияние

algorithm — алгоритм поиска ближайших соседей:
'auto' — выбор автоматически;
'ball_tree' — дерево Ball Tree;
'kd_tree' — дерево KD Tree;
'brute' — полный перебор всех объектов

leaf_size — размер листьев дерева поиска. Влияет на скорость поиска и потребление памяти

p — параметр степени для метрики Minkowski:
p=1 — Manhattan;
p=2 — Euclidean

metric — метрика вычисления расстояния между объектами:
'minkowski', 'euclidean', 'manhattan' и другие

metric_params — дополнительные параметры выбранной метрики (обычно не используются)

n_jobs — количество потоков для поиска соседей:
None — один поток;
-1 — использовать все доступные ядра процессора

Вывод:
Для моего датасета KNN подходит хорошо, так как классы имеют нелинейную форму (круг и кольцо). 
Масштабирование признаков обязательно, поскольку алгоритм использует расстояния между объектами. 
Подбор гиперпараметров позволяет выбрать оптимальное число соседей, 
способ их взвешивания и наиболее подходящую метрику расстояния.
'''