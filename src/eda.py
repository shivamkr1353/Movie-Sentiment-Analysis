import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv("../dataset/imdb_dataset.csv")

print("Dataset Shape:", df.shape)
print("\nColumn Names:", df.columns)
print("\nSample Data:")
print(df.head())


print("\nSentiment Distribution:")
print(df['sentiment'].value_counts())


df['text_length'] = df['review'].apply(len)

plt.hist(df['text_length'], bins=50)
plt.xlabel("Review Length")
plt.ylabel("Frequency")
plt.title("Review Length Distribution")
plt.show()
