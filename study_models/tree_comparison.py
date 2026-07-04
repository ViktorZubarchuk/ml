import numpy as np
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

def calc_metrics(y_test, y_pred, y_proba):
    class_rep = classification_report(y_test, y_pred)
    acc_score = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr")
    f1 = f1_score(y_test, y_pred, average="macro")
    return class_rep, acc_score, roc_auc, f1

def print_results(results):
    for model_name, metrics in results.items():
        print(f"\n\n\n{model_name}")
        print(f"Accuracy: {metrics['accuracy']:.2f}")
        print(f"ROC-AUC:  {metrics['roc_auc']:.2f}")
        print(f"F1-score: {metrics['f1']:.2f}")
        print(metrics["classification_report"])

def train_pred_model(model, X_train, X_test, y_train):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    return y_pred, y_proba

def train_pred_grid(grid, X_train, X_test, y_train):
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)
    return y_pred, y_proba
    

models = {
    "Decision Tree": {
        'model': DecisionTreeClassifier(),
        'param_grid': {
            'criterion': ['gini', 'entropy'],
            'splitter': ['best', 'random'],
            'max_depth': range(4, 21, 2),
            'min_samples_split': range (4, 21, 2),
            'min_samples_leaf': range(1, 10, 2),
            'min_impurity_decrease': [0.0, 0.05, 0.1]
            }
        },
    "Random Forest": {
        'model': RandomForestClassifier(),
        'param_grid': {

            }
        },
    "Gradient Boosting": {
        'model': GradientBoostingClassifier(),
        'param_grid': {

            }
        },
    "Hist Gradient Boosting": {
        'model': HistGradientBoostingClassifier(),
        'param_grid': {

            }
        },
}
results = {}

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
# visualization_dataset(X, y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

for model_name, config in models.items():
    model = config['model']
    param_grid = config['param_grid']
    y_pred, y_proba = train_pred_model(model, X_train, X_test, y_train)
    class_rep, acc_score, roc_auc, f1 = calc_metrics(y_test, y_pred, y_proba)
    results[model_name] = {
        "accuracy": acc_score,
        "roc_auc": roc_auc,
        "f1": f1,
        "classification_report": class_rep
    }
print_results(results)

# resume_model('DesTree без подбора гиперпараметров(destree_0)',y_test, y_pred_0, y_proba_0, model = destree_0)
# resume_model('DesTree с подбором гиперпараметров(destree)',y_test, y_pred, y_proba, grid = grid)
