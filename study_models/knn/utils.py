import matplotlib.pyplot as plt
from sklearn.metrics import  f1_score, accuracy_score, classification_report, roc_auc_score

def visualization_dataset(X, y):
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', s=15)
    plt.title("Синтетический датасет для KNN (вручную)")
    plt.show()

def calc_metrics(y_test, y_pred, y_proba):
    f1 = f1_score(y_test, y_pred)
    class_rep = classification_report(y_test, y_pred)
    acc_score = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba[:, 1])
    return f1, acc_score, roc_auc, class_rep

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
    
def print_results(results):
    for model_name, metrics in results.items():
        print(f"\n\n\n{model_name}")
        print(f"F1-score: {metrics['f1']:.3f}")
        print(f"Accuracy: {metrics['acc_score']:.3f}")
        print(f"ROC-AUC:  {metrics['roc_auc']:.3f}")
        print(f"Classification_report:\n{metrics['class_rep']}")
        print(f"Params: {metrics['params']}")
        if 'grid_best_score' in metrics:
            print(f"F1-score(grid): {metrics['grid_best_score']:.3f}")