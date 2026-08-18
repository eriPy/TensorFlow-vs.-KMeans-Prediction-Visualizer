import tensorflow as tf

class SaveStatus(tf.keras.callbacks.Callback):
    def __init__(self, x_sample):
        self.x_sample = x_sample
        self.predictions_by_epoch = []

    def on_epoch_end(self, epoch, logs = None):
        pred = self.model.predict(self.x_sample, verbose=0)
        self.predictions_by_epoch.append(pred.flatten())