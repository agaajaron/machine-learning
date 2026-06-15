# %% [markdown]
# # A practical introduction to Keras Callbacks
# 
# This is a notebook for the medium article [A practical introduction to Keras Callbacks](https://medium.com/@bindiatwork/a-practical-introduction-to-keras-callbacks-in-tensorflow-2-705d0c584966)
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

# %%
def get_test_accuracy(model, x_test, y_test):
    test_loss, test_acc = model.evaluate(x=x_test, y=y_test, verbose=0)
    print('accuracy: {acc:0.3f}'.format(acc=test_acc))

# %% [markdown]
# ## Fashion MMIST dataset

# %%
fashion_mnist = keras.datasets.fashion_mnist
(X_train_full, y_train_full), (X_test, y_test) = fashion_mnist.load_data()

# %%
X_train_full.shape

# %%
X_train_full.dtype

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
# ### 1. EarlyStopping

# %%
from tensorflow.keras.callbacks import EarlyStopping

# %%
early_stopping = EarlyStopping()

# %%
history = model.fit(
    X_train, 
    y_train, 
    epochs=50, 
    validation_split=0.20, 
    batch_size=64, 
    verbose=2,
    callbacks=[early_stopping]
)

# %%
plot_metric(history, 'loss')

# %% [markdown]
# #### Customizing early stopping

# %%
# Create a new model
model = create_model()

# %%
custom_early_stopping = EarlyStopping(
    monitor='val_accuracy', 
    patience=3, 
    min_delta=0.001, 
    mode='max'
)

# %%
history_custom = model.fit(
    X_train, 
    y_train, 
    epochs=50, 
    validation_split=0.20, 
    batch_size=64, 
    verbose=2,
    callbacks=[custom_early_stopping]
)

# %%
plot_metric(history_custom, 'accuracy')

# %% [markdown]
# ### 2. CSVLogger

# %%
from tensorflow.keras.callbacks import CSVLogger

# %%
csv_log = CSVLogger("results.csv")

# %%
# Create a new model
model = create_model()

# %%
history_csv_logger = model.fit(
    X_train, 
    y_train, 
    epochs=10, 
    validation_split=0.20, 
    batch_size=64, 
    verbose=2,
    callbacks=[csv_log]
)

# %%
# Load the CSV
import pandas as pd

pd.read_csv("results.csv", index_col='epoch')

# %% [markdown]
# ## 3. ModelCheckpoint

# %%
from tensorflow.keras.callbacks import ModelCheckpoint

# %%
checkpoint_path = 'model_checkpoints/'
checkpoint = ModelCheckpoint(
    filepath=checkpoint_path,
    save_freq='epoch',
    save_weights_only=True,
    verbose=1
)

# %%
# Create a new model
model = create_model()

# %%
history_checkpoint = model.fit(
    X_train, 
    y_train, 
    epochs=5, 
    validation_split=0.20, 
    batch_size=64, 
    verbose=2,
    callbacks=[checkpoint]
)

# %%
get_test_accuracy(model, X_test, y_test)

# %% [markdown]
# #### Create a new model and load weights

# %%
# Create a new model
new_model = create_model()

# %%
# Without loading weight
get_test_accuracy(new_model, X_test, y_test)

# %%
# Load weights
new_model.load_weights('model_checkpoints/')
# Now test it and the accuracy should be the same as before
get_test_accuracy(new_model, X_test, y_test)

# %% [markdown]
# ## 4. ReduceLROnPlateau

# %%
from tensorflow.keras.callbacks import ReduceLROnPlateau

# %%
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', 
    factor=0.2,   
    patience=2, 
    min_lr=0.001,
    verbose=2
)

# %%
# Create a new model
model = create_model()

# %%
history_reduce_lr = model.fit(
    X_train, 
    y_train, 
    epochs=50, 
    validation_split=0.20, 
    batch_size=64, 
    verbose=2,
    callbacks=[reduce_lr]
)

# %%
plot_lr(history_reduce_lr)

# %%
plot_metric(history_reduce_lr, 'loss')

# %% [markdown]
# ## 5. LearningRateScheduler

# %%
from tensorflow.keras.callbacks import LearningRateScheduler

# %%
def lr_decay(epoch, lr):
    if epoch != 0 and epoch % 5 == 0:
        return lr * 0.2
    return lr

# %%
# Create a new model
model = create_model()

# %%
history_lr_schedule = model.fit(
    X_train, 
    y_train, 
    epochs=20, 
    validation_split=0.20, 
    batch_size=64, 
    verbose=2,
    callbacks=[LearningRateScheduler(lr_decay, verbose=1)]
)

# %%
plot_lr(history_lr_schedule)

# %% [markdown]
# ## 6. LambdaCallback

# %%
from tensorflow.keras.callbacks import LambdaCallback

# %%
epoch_callback = LambdaCallback(
    on_epoch_begin=lambda epoch,logs: print('Starting Epoch {}!'.format(epoch+1))
)

batch_loss_callback = LambdaCallback(
    on_batch_end=lambda batch,logs: print('\n After batch {}, the loss is {:7.2f}.'.format(batch, logs['loss']))
)

train_finish_callback = LambdaCallback(
    on_train_end=lambda logs: print('Training finished!')
)

# %%
# Create a new model
model = create_model()

# %%
history_lambda_callback = model.fit(
    X_train, 
    y_train,
    epochs=2,                  # change epoch to 2 for demo purpose 
    validation_split=0.20, 
    batch_size=2000,           # change to 2000 for demo purpose
    verbose=False,
    callbacks=[epoch_callback, batch_loss_callback, train_finish_callback]
)

# %% [markdown]
# ## That's it
# 
# Thanks
# 
# This is a notebook for the medium article [A practical introduction to Keras Callbacks](https://medium.com/@bindiatwork/a-practical-introduction-to-keras-callbacks-in-tensorflow-2-705d0c584966)
# 
# Please check out article for instructions

# %%


