import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

def visualization_dataset(X, y):
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', s=15)
    plt.title("Синтетический датасет для KNN (вручную)")
    plt.show()

def print_metrics(y_test, y_pred, y_proba):
    class_rep = classification_report(y_test, y_pred)
    acc_score = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    print(f'classification_report:\n{class_rep}')
    print(f'accuracy_score = {acc_score:.2f}')
    print(f'roc_auc_score = {roc_auc:.2f}')

def resume_model(name, y_test, y_pred, y_proba, model = None, grid = None):
    print(f'\n\n{name}')
    print_metrics(y_test, y_pred, y_proba)

    if grid is not None:
        print(f'grid best f1 = {grid.best_score_:.2f}')
        print(f'grid best params = {grid.best_params_}')
    elif model is not None:
        print(f'params = {model.get_params()}')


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
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_0 = KNeighborsClassifier()
knn_0.fit(X_train_scaled, y_train)
y_pred_0 = knn_0.predict(X_test_scaled)
y_proba_0 = knn_0.predict_proba(X_test_scaled)[:, 1]

param_grid_knn = {
    'n_neighbors': range(3, 31, 2),
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan', 'minkowski']
}

knn = KNeighborsClassifier()
grid = GridSearchCV(knn, param_grid_knn, cv = 5, scoring='f1')
grid.fit(X_train_scaled, y_train)
best_knn = grid.best_estimator_
y_pred = best_knn.predict(X_test_scaled)
y_proba = best_knn.predict_proba(X_test_scaled)[:, 1]

resume_model('KNN без подбора гиперпараметров (knn_0)', y_test, y_pred_0, y_proba=y_proba_0, model = knn_0)
resume_model('KNN с подбором гиперпараметров (knn)', y_test, y_pred, y_proba=y_proba, grid = grid)
visualization_dataset(X, y)
