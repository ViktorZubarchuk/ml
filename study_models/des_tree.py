import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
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
# 0 — внутреннее кольцо 
angle_0 = np.random.uniform(0, 3*np.pi, n_samples)
radius_0 = np.random.normal(loc=3, scale=0.7, size=n_samples)
x0 = np.c_[radius_0 * np.cos(angle_0), radius_0 * np.sin(angle_0)]
y0 = np.zeros(n_samples)
# 1 — внешнее кольцо
angle_1 = np.random.uniform(0, 6*np.pi, n_samples)
radius_1 = np.random.normal(loc=6, scale=1.0, size=n_samples)
x1 = np.c_[radius_1 * np.cos(angle_1), radius_1 * np.sin(angle_1)]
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

destree_0 = DecisionTreeClassifier()
destree_0.fit(X_train_scaled, y_train)
y_pred_0 = destree_0.predict(X_test_scaled)
y_proba_0 = destree_0.predict_proba(X_test_scaled)[:, 1]
resume_model('DesTree без подбора гиперпараметров(destree_0)',y_test, y_pred_0, y_proba_0, model = destree_0)

