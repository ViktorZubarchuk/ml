import joblib
import pandas as pd

model = joblib.load('best_model.joblib')

def predict_count_bikes()