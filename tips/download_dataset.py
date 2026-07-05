import seaborn as sns
import pandas as pd

tips = sns.load_dataset("tips")

tips.to_csv("tips.csv", index=False)

print("Dataset download")