import joblib
import pandas as pd

model = joblib.load('best_model.joblib')

def predict_count_bikes(
    datetime,
    season,
    holiday,
    workingday,
    weather,
    temp,
    atemp,
    humidity,
    windspeed
):
    X = pd.DataFrame({
        'datetime': pd.to_datetime(datetime),
        'season': season,
        'holiday': holiday,
        'workingday': workingday,
        'weather': weather,
        'temp': temp,
        'atemp': atemp,
        'humidity': humidity,
        'windspeed': windspeed
    })
    prediction = model.predict(X)
    return max(0, round(prediction[0]))


# Example
prediction = predict_count_bikes(
    datetime='2012-01-01 08:00:00',
    season=1,
    holiday=0,
    workingday=0,
    weather=1,
    temp=10.5,
    atemp=12.0,
    humidity=65,
    windspeed=12.5
)

print(f'Предсказанное количество аренд: {prediction}')
