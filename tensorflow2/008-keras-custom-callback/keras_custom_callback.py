# %% [markdown]
# # Keras Custom callback 
# 
# This is a notebook for the medium article [Building Custom Callbacks with Keras and TensorFlow 2](https://bindichen.medium.com/building-custom-callbacks-with-keras-and-tensorflow-2-85e1b79915a3)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

from tensorflow import keras
import tensorflow as tf
import matplotlib.pyplot as plt

# %% [markdown]
# ### Helper function to plot metric

# %%
# %matplotlib inline
# %config InlineBackend.figure_format = 'svg'
def plot_metric(history, metric):
    train_metrics = history.history[metric]
    val_metrics = history.history['val_'+metric]
    epochs = range(1, len(train_metrics) + 1)
    plt.plot(epochs, train_metrics)
    plt.plot(epochs, val_metrics)
    plt.title('Training and validation '+ metric)
    plt.xlabel("Epochs")
    plt.ylabel(metric)
    plt.legend(["train_"+metric, 'val_'+metric])
    plt.show()

# %%
def plot_lr(history):
    learning_rate = history.history['lr']
    epochs = range(1, len(learning_rate) + 1)
    plt.plot(epochs, learning_rate)
    plt.title('Learning rate')
    plt.xlabel('Epochs')
    plt.ylabel('Learning rate')
    plt.show()

# %% [markdown]
# ## Fashion MNIST dataset

# %%
fashion_mnist = keras.datasets.fashion_mnist
(X_train_full, y_train_full), (X_test, y_test) = fashion_mnist.load_data()

# %%
X_train_full.shape

# %%
X_train_full.dtype

# %%
X_test.shape

# %%
y_test.dtype

# %%
# For faster training, let's use a subset 10,000
X_train, y_train = X_train_full[:10000] / 255.0, y_train_full[:10000]

# %% [markdown]
# ## Building a NN model

# %%
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

def create_model(): 
    model = Sequential([
        Flatten(input_shape=(28, 28)),
        Dense(300, activation='relu'),
        Dense(100, activation='relu'),
        Dense(10, activation='softmax'),
    ])
    model.compile(
        optimizer='sgd', 
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']
    )
    return model

# %%
model = create_model()
model.summary()

# %% [markdown]
# ## 1. Building a custom callback for training

# %%
from tensorflow.keras.callbacks import Callback

class TrainingCallback(Callback):
    
    def on_train_begin(self, logs=None):
        print("Starting training...")
        
    def on_epoch_begin(self, epoch, logs=None):
        print(f"Starting epoch {epoch}")

    def on_train_batch_begin(self, batch, logs=None):
        print(f"Training: Starting batch {batch}")
        
    def on_train_batch_end(self, batch, logs=None):
        print(f"Training: Finished batch {batch}, loss is {logs['loss']}")
        
    def on_epoch_end(self, epoch, logs=None):
        print(f"Finished epoch {epoch}, loss is {logs['loss']}, accuracy is {logs['accuracy']}")
        
    def on_train_end(self, logs=None):
        print("Finished training")

# %%
history = model.fit(
    X_train, 
    y_train, 
    epochs=2, 
    validation_split=0.20, 
    batch_size=4000, 
    verbose=2,
    callbacks=[TrainingCallback()]
)

# %% [markdown]
# ## 2. Building a custom callback for testing

# %%
class TestingCallback(Callback):
    
    def on_test_begin(self, logs=None):
        print("Starting testing ...")
        
    def on_test_batch_begin(self, batch, logs=None):
        print(f"Testing: Starting batch {batch}")
    
    def on_test_batch_end(self, batch, logs=None):
        print(f"Testing: Finished batch {batch}")
        
    def on_test_end(self, logs=None):
        print("Finished testing")

# %%
model.evaluate(X_test, y_test, verbose=False, callbacks=[TestingCallback()], batch_size=2000)

# %% [markdown]
# ## 3. Building a custom callback for prediction

# %%
class PredictionCallback(Callback):
    
    def on_predict_begin(self, logs=None):
        print("Starting prediction ...")
    
    def on_predict_batch_begin(self, batch, logs=None):
        print(f"Prediction: Starting batch {batch}")
        
    def on_predict_batch_end(self, batch, logs=None):
        print(f"Prediction: Finish batch {batch}")
    
    def on_predict_end(self, logs=None):
        print("Finished prediction")

# %%
model.predict(X_test, verbose=False, callbacks=[PredictionCallback()], batch_size=2000)

# %% [markdown]
# ## 2. Examples of Keras callback applications
# Reference: https://keras.io/guides/writing_your_own_callbacks/

# %% [markdown]
# ### 2.1 Real-time plot 

# %%
import numpy as np

fig = plt.figure(figsize=(12,4))
# Create plots inside the figures
ax = fig.add_subplot()
ax.set_xlabel('Epoch #')
ax.set_ylabel('loss')

class TrainingPlot(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs={}):
        # Initialize the lists for holding losses
        self.losses = []
    
    def on_epoch_end(self, epoch, logs={}):
        # Append the losses to the lists
        self.losses.append(logs['loss'])
        
        # Plot
        epochs = np.arange(0, len(self.losses))
        ax.plot(epochs, self.losses, "b-")
        fig.canvas.draw()

# %%
model = create_model()

# %%
history = model.fit(
    X_train, 
    y_train, 
    epochs=20, 
    validation_split=0.20, 
    batch_size=64, 
    verbose=2,
    callbacks=[TrainingPlot()]
)

# %% [markdown]
# ### 2.2 Early stopping at minimum loss
# 
# **Note:** this example is originally from Keras guide ["Writing your own callbacks"](https://keras.io/guides/writing_your_own_callbacks/#examples-of-keras-callback-applications), please check out the official documentation for details.

# %%
import numpy as np


class EarlyStoppingAtMinLoss(keras.callbacks.Callback):
    """Stop training when the loss is at its min, i.e. the loss stops decreasing.

  Arguments:
      patience: Number of epochs to wait after min has been hit. After this
      number of no improvement, training stops.
  """

    def __init__(self, patience=0):
        super(EarlyStoppingAtMinLoss, self).__init__()
        self.patience = patience
        # best_weights to store the weights at which the minimum loss occurs.
        self.best_weights = None

    def on_train_begin(self, logs=None):
        # The number of epoch it has waited when loss is no longer minimum.
        self.wait = 0
        # The epoch the training stops at.
        self.stopped_epoch = 0
        # Initialize the best as infinity.
        self.best = np.Inf

    def on_epoch_end(self, epoch, logs=None):
        current = logs.get("loss")
        if np.less(current, self.best):
            self.best = current
            self.wait = 0
            # Record the best weights if current results is better (less).
            self.best_weights = self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                self.model.stop_training = True
                print("Restoring model weights from the end of the best epoch.")
                self.model.set_weights(self.best_weights)

    def on_train_end(self, logs=None):
        if self.stopped_epoch > 0:
            print("Epoch %05d: early stopping" % (self.stopped_epoch + 1))

# %%
model = create_model()

# %%
history = model.fit(
    X_train, 
    y_train, 
    epochs=50, 
    validation_split=0.20, 
    batch_size=64, 
    verbose=2,
    callbacks=[EarlyStoppingAtMinLoss()]
)

# %% [markdown]
# ### 2.3 Learning rate scheduler
# 
# **Note:** this example is originally from Keras guide ["Writing your own callbacks"](https://keras.io/guides/writing_your_own_callbacks/#examples-of-keras-callback-applications), please check out the official documentation for details.

# %%
class CustomLearningRateScheduler(Callback):
    """Learning rate scheduler which sets the learning rate according to schedule.

  Arguments:
      schedule: a function that takes an epoch index
          (integer, indexed from 0) and current learning rate
          as inputs and returns a new learning rate as output (float).
  """

    def __init__(self, schedule):
        super(CustomLearningRateScheduler, self).__init__()
        self.schedule = schedule

    def on_epoch_begin(self, epoch, logs=None):
        if not hasattr(self.model.optimizer, "lr"):
            raise ValueError('Optimizer must have a "lr" attribute.')
        # Get the current learning rate from model's optimizer.
        lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        # Call schedule function to get the scheduled learning rate.
        scheduled_lr = self.schedule(epoch, lr)
        # Set the value back to the optimizer before this epoch starts
        tf.keras.backend.set_value(self.model.optimizer.lr, scheduled_lr)
        print("\nEpoch %05d: Learning rate is %6.4f." % (epoch, scheduled_lr))


LR_SCHEDULE = [
    # (epoch to start, learning rate) tuples
    (3, 0.05),
    (6, 0.01),
    (9, 0.005),
    (12, 0.001),
]


def lr_schedule(epoch, lr):
    """Helper function to retrieve the scheduled learning rate based on epoch."""
    if epoch < LR_SCHEDULE[0][0] or epoch > LR_SCHEDULE[-1][0]:
        return lr
    for i in range(len(LR_SCHEDULE)):
        if epoch == LR_SCHEDULE[i][0]:
            return LR_SCHEDULE[i][1]
    return lr

# %%
model = create_model()

# %%
history = model.fit(
    X_train, 
    y_train, 
    epochs=15, 
    validation_split=0.20, 
    batch_size=64, 
    verbose=2,
    callbacks=[CustomLearningRateScheduler(lr_schedule)]
)

# %%


# %%


# %%


