import joblib
import pandas as pd
import numpy as np

# Загружаем модель
model = joblib.load('best_model.pkl')

def predict_price(MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude):
    """
    Предсказание стоимости дома
    
    Args:
        MedInc: медианный доход в районе
        HouseAge: средний возраст домов
        AveRooms: среднее количество комнат
        AveBedrms: среднее количество спален
        Population: население района
        AveOccup: среднее количество жильцов
        Latitude: широта
        Longitude: долгота
    
    Returns:
        float: предсказанная стоимость (в сотнях тысяч долларов)
    """
    house = pd.DataFrame({
        'MedInc': [MedInc],
        'HouseAge': [HouseAge],
        'AveRooms': [AveRooms],
        'AveBedrms': [AveBedrms],
        'Population': [Population],
        'AveOccup': [AveOccup],
        'Latitude': [Latitude],
        'Longitude': [Longitude]
    })
    
    price = model.predict(house)[0]
    return price

if __name__ == "__main__":
    # Пример: Дом в Лос-Анджелесе
    house1 = {
        'MedInc': 5.0,
        'HouseAge': 30.0,
        'AveRooms': 6.0,
        'AveBedrms': 1.5,
        'Population': 1000.0,
        'AveOccup': 3.0,
        'Latitude': 34.0,
        'Longitude': -118.0
    }
    
    predicted_price = predict_price(**house1)
    
    print("\n\nПРЕДСКАЗАНИЕ СТОИМОСТИ ДОМА")
    print(f"MedInc:          {house1['MedInc']}")
    print(f"HouseAge:        {house1['HouseAge']}")
    print(f"AveRooms:        {house1['AveRooms']}")
    print(f"AveBedrms:       {house1['AveBedrms']}")
    print(f"Population:      {house1['Population']}")
    print(f"AveOccup:        {house1['AveOccup']}")
    print(f"Latitude:        {house1['Latitude']}")
    print(f"Longitude:       {house1['Longitude']}")
    print(f"\nРекомендуемая стоимость: ${predicted_price * 100000:.2f}")