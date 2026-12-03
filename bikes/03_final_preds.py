import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from utils import *

grid_best_models = joblib.load("grid_best_models.joblib")
top3_models = pd.read_excel("top3_models.xlsx", index_col=0)

test_df = pd.read_csv('data/test.csv')
test_df = prep_df(test_df)

X_test = test_df.drop(columns = ['count', 'casual', 'registered'])
y_test = test_df['count']
cat_features = ["season", "weather"]
num_features = [
    col for col in X_test.columns
    if col not in cat_features
]

final_results = {}
for model_name in top3_models.index:
    print(model_name)
    model = grid_best_models[model_name]

    y_pred = model.predict(X_test)
    rmsle_test, rmse_test, mae_test = calc_metrics(y_test, y_pred)
    final_results[model_name] = {
        'Test RMSLE': rmsle_test,
        'Test RMSE': rmse_test,
        'Test MAE': mae_test
    }

final_results_df = pd.DataFrame(final_results).T
final_results_df.sort_values('Test RMSLE')
final_results_df.to_excel('final_results.xlsx')

best_model = final_results_df.nsmallest(1, 'Test RMSLE')      
joblib.dump(grid_best_models[best_model], 'best_model.joblib')