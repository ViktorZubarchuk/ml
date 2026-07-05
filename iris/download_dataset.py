from sklearn.datasets import load_iris
import pandas as pd
import joblib

iris = load_iris()
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
iris_df["target"] = iris.target

iris_df.to_csv("iris.csv", index=False)
joblib.dump(iris.target_names, "iris_class_names.pkl")

print("Dataset download")