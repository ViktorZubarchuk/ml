import pandas as pd
from utils import print_df_info
'''
Описание признаков датасета California Housing:
MedInc    - медианный доход жителей района (в десятках тысяч долларов США).
HouseAge  - медианный возраст домов в районе (в годах).
AveRooms  - среднее количество комнат на одно домохозяйство.
AveBedrms - среднее количество спален на одно домохозяйство.
Population - численность населения района.
AveOccup  - среднее количество жителей на одно домохозяйство.
Latitude  - географическая широта района.
Longitude - географическая долгота района.

MedHouseVal(target) - медианная стоимость жилья в районе
            (в сотнях тысяч долларов США).
'''

df = pd.read_csv("california_housing.csv")

if __name__ == "__main__":
    print_df_info(df)