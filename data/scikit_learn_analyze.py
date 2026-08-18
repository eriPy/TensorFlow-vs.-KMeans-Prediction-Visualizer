import seaborn as sns
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

df = sns.load_dataset("tips")

x = df[["total_bill", "size"]]
y = df["tip"]
x_train, x_test, y_train, y_test = train_test_split(x.to_numpy(), y.to_numpy(), test_size=0.2, random_state=42)

model = KMeans(n_clusters=3, random_state=42)

groups_training = model.fit_predict(x_train)
group_mean = [y_train[groups_training == g].mean() for g in range(3)]
group_test = model.predict(x_test)

predictions = np.array([group_mean[g] for g in group_test])
last_predictions = predictions[-30:]