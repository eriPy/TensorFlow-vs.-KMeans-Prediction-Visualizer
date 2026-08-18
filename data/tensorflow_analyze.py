import tensorflow as tf
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from service.save_status import SaveStatus

df = sns.load_dataset("tips")

x = df[["total_bill", "size"]]
y = df["tip"]
x_array = x.to_numpy()
y_array = y.to_numpy()

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation="relu", input_shape=(2,)),
    tf.keras.layers.Dense(1)
])
x_train, x_test, y_train, y_test = train_test_split(x_array, y_array, test_size=0.2, random_state=42)
last_x_rows = x_test[-30:]
last_y_rows = y_test[-30:]
model.compile(optimizer="adam", loss="mse", metrics=["mae"])

catcher = SaveStatus(last_x_rows)
model.fit(x_train, y_train, epochs=50, callbacks=[catcher])

first_epoch_data = catcher.predictions_by_epoch[0]
last_epoch_data = catcher.predictions_by_epoch[-1]
difference_beetwen_epochs = np.array(last_epoch_data) - np.array(first_epoch_data)
first_mean_error = np.abs(np.array(first_epoch_data) - last_y_rows)
last_mean_error = np.abs(np.array(last_epoch_data) - last_y_rows)