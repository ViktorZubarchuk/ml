import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

def calc_metrics(y_test, y_pred):
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    class_rep = classification_report(y_test, y_pred)
    conf_mat = confusion_matrix(y_test, y_pred)
    return accuracy, f1, class_rep, conf_mat

def train_pred_model(model, X_train, X_test, y_train):
    model.fit(X_train, y_train)
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    params = model.named_steps['model'].get_params()
    return y_pred_train, y_pred_test, params

def train_pred_grid(grid, X_train, X_test, y_train):
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)
    params = grid.best_params_
    grid_best_score = grid.best_score_
    return y_pred_train, y_pred_test, params, grid_best_score, grid

def print_results(results):
    for model_name, metrics in results.items():
        print(f"\n\n\n\nModel: {model_name}")

        # Metrics
        print("\nMetrics")
        print(f"Train Accuracy: {metrics['accuracy_train']:.3f}")
        print(f"Test Accuracy: {metrics['accuracy_test']:.3f}")

        print(f"Train F1: {metrics['f1_train']:.3f}")

        if 'f1_cv' in metrics:
            print(f"CV F1: {metrics['f1_cv']:.3f}")

        print(f"Test F1: {metrics['f1_test']:.3f}")

        f1_gap = metrics['f1_train'] - metrics['f1_test']
        print(f"F1 Gap: {f1_gap:.3f}")

        # Classification reports
        print("\nClassification Report: Train")
        print(metrics['class_rep_train'])

        print("Classification Report: Test")
        print(metrics['class_rep_test'])

        # Confusion matrices
        print("Confusion Matrix: Train")
        print(metrics['conf_mat_train'])

        print("Confusion Matrix: Test")
        print(metrics['conf_mat_test'])

        # Parameters
        print("\nParameters")
        print(metrics['params'])

def models_comparison(results):
    best_model_name = None
    best_metrics = None
    best_f1 = -np.inf
    for model_name, metrics in results.items():
        test_f1 = metrics['f1_test']
        if test_f1 > best_f1:
            best_f1 = test_f1
            best_model_name = model_name
            best_metrics = metrics

    train_f1 = best_metrics['f1_train']
    cv_f1 = best_metrics.get('f1_cv', np.nan)
    f1_gap = train_f1 - best_f1

    print("Model comparison")
    print(f"\nBest model:       {best_model_name}")
    print(f"Train F1:         {train_f1:.3f}")

    if not np.isnan(cv_f1):
        print(f"CV F1:            {cv_f1:.3f}")

    print(f"Test F1:          {best_f1:.3f}")
    print(f"F1 Gap:           {f1_gap:.3f}")
    print(f"Test Accuracy:    {best_metrics['accuracy_test']:.3f}")

    print("\nBest parameters:")
    print(best_metrics['params'])

    if f1_gap > 0.10:
        print("\nPossible overfitting")
    elif f1_gap > 0.05:
        print("\nModerate train/test gap")
    else:
        print("\nGood generalization")

    return best_model_name, best_f1


def print_df_info(df):
    print("ОСНОВНАЯ ИНФОРМАЦИЯ О ДАННЫХ")
    
    print("\n1. Первые 5 строк:")
    print(df.head())

    print("\n2. Размер датасета:")
    print(f"Строк: {df.shape[0]}")
    print(f"Столбцов: {df.shape[1]}")

    print("\n3. Названия столбцов:")
    print(df.columns.tolist())

    print("\n4. Общая информация:")
    df.info()

    print("\n5. Количество пропущенных значений:")
    print(df.isnull().sum())

    print("\n6. Распределение классов:")
    print(df['label'].value_counts())
