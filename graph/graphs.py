import matplotlib.pyplot as plt
import numpy as np
from data.tensorflow_analyze import first_epoch_data, last_y_rows, last_epoch_data
from data.scikit_learn_analyze import last_predictions

def create_graphs():
    x = np.arange(1, 31)
    wide = 0.4

    first_epoch_columns = np.abs(np.array(first_epoch_data) / np.array(last_y_rows))
    last_epoch_columns = np.array(last_epoch_data) / np.array(last_y_rows)

    scity_learn_colums = np.array(last_predictions) / np.array(last_y_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.bar(x - wide/2, first_epoch_columns, width=wide, color="orange", label="first epoch data")
    ax1.bar(x + wide/2, last_epoch_columns, width=wide, color="blue", label="last epoch data")
    ax1.axhline(y=1.0, color="gray", linestyle="--", label="match")

    ax1.set_xlabel("row")
    ax1.set_ylabel("predictions/real")
    ax1.set_title("First epoch vs Last epoch by row from TensorFlow")
    ax1.legend()

    ax2.bar(x, scity_learn_colums, color="orange", label="predictions")
    ax2.axhline(y=1.0, color="gray", linestyle="--", label="match")

    ax2.set_xlabel("row")
    ax2.set_ylabel("predictions/real")
    ax2.set_title("Predictions from scikit-learn")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("Data comparation")
    plt.show()