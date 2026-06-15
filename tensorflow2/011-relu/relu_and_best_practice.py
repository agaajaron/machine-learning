# %% [markdown]
# # Why ReLU in Deep Learning and the best practice to use it
# 
# This is a notebook for the medium article [Why Rectified Linear Unit (ReLU) in Deep Learning and the best practice to use it with TensorFlow](https://bindichen.medium.com/why-rectified-linear-unit-relu-in-deep-learning-and-the-best-practice-to-use-it-with-tensorflow-e9880933b7ef)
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
import numpy as np

# %% [markdown]
# ## Helper function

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

# %% [markdown]
# ## 1. Sigmoid and Tanh

# %%
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# %%
z = np.linspace(-7, 7, 200)

# %%
plt.figure(figsize=(11,4))

plt.subplot(1,2,1)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 3.2], 'k-', linewidth=1)
plt.plot([-7,7], [1,1], 'k--', linewidth=1)
# Plot sigmoid
plt.plot(z, sigmoid(z), "b-", linewidth=2, label="Sigmoid")
plt.grid(True)
plt.title("Sigmoid activation function", fontsize=14)
plt.axis([-5, 5, -1.2, 1.2])

plt.subplot(1,2,2)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([-5, 5], [-1, -1], 'k--', linewidth=1)
plt.plot([0, 0], [-2.2, 3.2], 'k-', linewidth=1)
plt.plot([-7,7], [1,1], 'k--', linewidth=1)
# Plot
plt.plot(z, np.tanh(z), "b-", linewidth=2, label="Tanh")
plt.grid(True)
plt.title("Tanh activation function", fontsize=14)
plt.axis([-5, 5, -1.2, 1.2])

plt.show()

# %%
def derivative(f, z, eps=0.000001):
    return (f(z + eps) - f(z - eps))/(2 * eps)

# %%
plt.figure(figsize=(11,8))

plt.subplot(2,2,1)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 3.2], 'k-', linewidth=1)
plt.plot([-7,7], [1,1], 'k--', linewidth=1)
# Plot sigmoid
plt.plot(z, sigmoid(z), "b-", linewidth=2, label="Sigmoid")
plt.grid(True)
plt.title("Sigmoid activation function", fontsize=14)
plt.axis([-5, 5, -1.2, 1.2])

plt.subplot(2,2,2)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([-5, 5], [-1, -1], 'k--', linewidth=1)
plt.plot([0, 0], [-2.2, 3.2], 'k-', linewidth=1)
plt.plot([-7,7], [1,1], 'k--', linewidth=1)
# Plot
plt.plot(z, np.tanh(z), "b-", linewidth=2, label="Tanh")
plt.grid(True)
plt.title("Tanh activation function", fontsize=14)
plt.axis([-5, 5, -1.2, 1.2])

plt.subplot(2,2,3)
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 3.2], 'k-', linewidth=1)
plt.plot(z, derivative(sigmoid, z), "g-", linewidth=2, label="Sigmoid")
plt.grid(True)
plt.title("Derivative of the Sigmoid", fontsize=14)
plt.axis([-5, 5, -1.2, 1.2])

plt.subplot(2,2,4)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 3.2], 'k-', linewidth=1)
# Plot
plt.plot(z, derivative(np.tanh, z), "g-", linewidth=2, label="Tanh")
plt.grid(True)
plt.title("Derivative of the Tanh", fontsize=14)
plt.axis([-5, 5, -1.2, 1.2])

plt.show()

# %% [markdown]
# ## Fashion MMIST dataset

# %%
fashion_mnist = keras.datasets.fashion_mnist
(X_train_full, y_train_full), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

X_train_full = X_train_full / 255.0
X_test = X_test / 255.0
X_valid, X_train = X_train_full[:5000], X_train_full[5000:]
y_valid, y_train = y_train_full[:5000], y_train_full[5000:]

# %%
X_train_full.shape

# %%
X_train_full.dtype

# %% [markdown]
# ## 1. Training a deep NN with ReLU
# 
# Let's first build a deep NN with ReLU and default `kernel_initializer`

# %%
tf.random.set_seed(42)
np.random.seed(42)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

def create_model(activation): 
    # By default, Keras uses Glorot initialization
    model = keras.models.Sequential()
    model.add(Flatten(input_shape=[28, 28]))
    model.add(Dense(300, activation=activation))
    for layer in range(49):
        model.add(Dense(100, activation=activation))
    model.add(Dense(10, activation="softmax"))
    
    
    model.compile(
        optimizer='sgd', 
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']
    )
    
    return model

# %%
model_relu = create_model(activation = 'relu')

# %%
history_relu = model_relu.fit(
    X_train, 
    y_train, 
    epochs=10,
    validation_data=(X_valid, y_valid),
)

# %%
plot_metric(history_relu, 'accuracy')

# %% [markdown]
# In this case, we can see that performance is quite poor on both the train and validation sets achieving around 10% accuracy. This suggests that the model as configured could not learn the problem nor generalize a solution.

# %% [markdown]
# ## 2. Train with He initialization and a smaller learning rate

# %%
np.random.seed(42)
tf.random.set_seed(42)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten


def create_model(activation, k_init): 
    model = keras.models.Sequential()
    model.add(Flatten(input_shape=[28, 28]))
    model.add(Dense(
        300, activation=activation, kernel_initializer=k_init))
    for layer in range(49):
        model.add(Dense(100, activation=activation, kernel_initializer=k_init))
    model.add(Dense(10, activation="softmax"))
    
    model.compile(
        optimizer=keras.optimizers.SGD(lr=1e-3), 
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']
    )
    
    return model

model_with_he = create_model(
    activation = 'relu', 
    k_init='he_normal'
)

# %%
history_relu_he = model_with_he.fit(
    X_train, 
    y_train, 
    epochs=10,
    validation_data=(X_valid, y_valid),
)

# %%
plot_metric(history_relu_he, 'accuracy')

# %% [markdown]
# ## 3. Comparing to moddels with Sigmoid and Tanh

# %%
tf.random.set_seed(42)
np.random.seed(42)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

def create_model(activation): 
    # By default, Keras uses Glorot initialization with a uniform distribution.
    model = keras.models.Sequential()
    model.add(Flatten(input_shape=[28, 28]))
    model.add(Dense(300, activation=activation))
    for layer in range(49):
        model.add(Dense(100, activation=activation))
    model.add(Dense(10, activation="softmax"))
     
    model.compile(
        optimizer=keras.optimizers.SGD(lr=1e-3), 
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']
    )
    
    return model


# %% [markdown]
# ### 3.1 Model with Sigmoid

# %%
model_sigmoid = create_model(activation = 'sigmoid')

# %%
history_sigmoid = model_sigmoid.fit(
    X_train, 
    y_train, 
    epochs=10,
    validation_data=(X_valid, y_valid),
)

# %% [markdown]
# ### 3.2 Model with Tanh

# %%
model_tanh = create_model(activation = 'tanh')

# %%
history_tanh = model_tanh.fit(
    X_train, 
    y_train, 
    epochs=10,
    validation_data=(X_valid, y_valid),
)

# %%
plt.figure(figsize=(10,6))

plt.plot(history_relu.history['accuracy'], 'gs-', label='relu train_accuracy', alpha=0.5)
plt.plot(history_relu.history['val_accuracy'], 'g*-', label='relu val_accuracy', alpha=0.5)

plt.plot(history_relu_he.history['accuracy'], 'bs-', label='relu_he train_accuracy', alpha=0.5)
plt.plot(history_relu_he.history['val_accuracy'], 'b*-', label='relu_he train_accuracy', alpha=0.5)

plt.plot(history_sigmoid.history['accuracy'], 'rs-', label='sigmoid train_accuracy', alpha=0.5)
plt.plot(history_sigmoid.history['val_accuracy'], 'r*-', label='sigmoid train_accuracy', alpha=0.5)

plt.plot(history_tanh.history['accuracy'], 'ms-', label='tanh train_accuracy', alpha=0.5)
plt.plot(history_tanh.history['val_accuracy'], 'm*-', label='tanh train_accuracy', alpha=0.5)

plt.legend()
plt.show()

# %% [markdown]
# Conclusion:
# * In this case, the model trained with ReLU and He Inititalization has the best performance, followed by the model trained with Tanh.Â 
# * We can see that models with ReLU and  Sigmoid are quite poor on both the train and validation sets achieving around 10% accuracy. This suggests that the two models as configured could not learn the problem nor generalize a solution.
# * In addition, we found the average execution time for the model trained with ReLU is about 32 seconds per epoch, comparing to average 40 seconds per epoch for the model trained with Sigmoid or  Tanh. It is 25% increase in term of the the convergence speed.

# %%


