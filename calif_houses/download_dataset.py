import pandas as pd
from sklearn.datasets import fetch_california_housing

dataset = fetch_california_housing()
df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
df["target"] = dataset.target

# сохраняем в файл
df.to_csv("california_housing.csv", index=False)

print("Dataset download")