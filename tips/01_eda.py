import pandas as pd
from utils import print_df_info

df = pd.read_csv("tips.csv")

if __name__ == "__main__":
    print_df_info(df)
