import pandas as pd

df = pd.read_csv('raw_dataset.csv', usecols=[0, 1], encoding='iso-8859-1')
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df.to_csv('dataset.csv', index=False)
