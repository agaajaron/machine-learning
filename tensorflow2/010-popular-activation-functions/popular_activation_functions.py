# %% [markdown]
# # Popular Activation functions
# 
# This is a notebook for the medium article [7 popular activation functions you should know in Deep Learning](https://bindichen.medium.com/7-popular-activation-functions-you-should-know-in-deep-learning-and-how-to-use-them-with-keras-and-27b4d838dfe6)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# %matplotlib inline

# %%
z = np.linspace(-7, 7, 200)

# %%
def derivative(f, z, eps=0.000001):
    return (f(z + eps) - f(z - eps))/(2 * eps)

# %% [markdown]
# ## 1. Sigmoid (Logistic)

# %%
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# %%
plt.figure(figsize=(11,4))

plt.subplot(1,2,1)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([-5, 5], [-1, -1], 'k--', linewidth=1)
plt.plot([0, 0], [-2.2, 3.2], 'k-', linewidth=1)
plt.plot([-7,7], [1,1], 'k--', linewidth=1)
# Plot sigmoid
plt.plot(z, sigmoid(z), "b-", linewidth=2, label="Sigmoid")
plt.grid(True)
plt.title("Sigmoid activation function", fontsize=14)
plt.axis([-7, 7, -0.2, 1.2])

plt.subplot(1,2,2)
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([-5, 5], [-1, -1], 'k--', linewidth=1)
plt.plot([0, 0], [-2.2, 3.2], 'k-', linewidth=1)
plt.plot(z, derivative(sigmoid, z), "b-", linewidth=2, label="Sigmoid")
plt.grid(True)
plt.title("Derivative", fontsize=14)
plt.axis([-7, 7, -0.2, 1.2])
plt.show()

# %% [markdown]
# ### How to use it with Keras and TensorFlow 2

# %%
from tensorflow.keras.layers import Dense

Dense(10, activation='sigmoid')

# %%
import tensorflow as tf
from tensorflow.keras.activations import sigmoid
z = tf.constant([-20, -1, 0, 1.2], dtype=tf.float32)
output = sigmoid(z)
output.numpy()

# %% [markdown]
# ## 2. Tanh

# %%
plt.figure(figsize=(11,4))

plt.subplot(1,2,1)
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

plt.subplot(1,2,2)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 3.2], 'k-', linewidth=1)
# Plot
plt.plot(z, derivative(np.tanh, z), "b-", linewidth=2, label="Tanh")
plt.grid(True)
plt.title("Derivative", fontsize=14)
plt.axis([-5, 5, -1.2, 1.2])
plt.show()

# %% [markdown]
# ### How to use it with Keras and TensorFlow 2

# %%
from tensorflow.keras.layers import Dense

Dense(10, activation='tanh')

# %%
import tensorflow as tf
from tensorflow.keras.activations import tanh

z = tf.constant([-20, -1, 0, 1.2], dtype=tf.float32)
output = tanh(z)
output.numpy()

# %% [markdown]
# ## 3. ReLU

# %%
def relu(z):
    return np.maximum(0, z)

# %%
plt.figure(figsize=(11,4))

plt.subplot(1, 2, 1)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 5], 'k-', linewidth=1)
# Plot
plt.plot(z, relu(z), "b-", linewidth=2, label="ReLU")
plt.grid(True)
plt.title("ReLU activation function", fontsize=14)
plt.axis([-5, 5, -0.2, 5])

plt.subplot(1, 2,2)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 5], 'k-', linewidth=1)
# Plot
plt.plot(z, derivative(relu, z), "b-", linewidth=2, label="ReLU")
plt.grid(True)
plt.title("Derivative", fontsize=14)
plt.axis([-5, 5, -0.2, 5])
plt.show()

# %% [markdown]
# ### How to use it with Keras and TensorFlow 2

# %%
from tensorflow.keras.layers import Dense

Dense(10, activation='relu')

# %%
import tensorflow as tf
from tensorflow.keras.activations import relu

z = tf.constant([-20, -1, 0, 1.2], dtype=tf.float32)
output = relu(z)
output.numpy()

# %% [markdown]
# ## 4. Leaky ReLU

# %%
def leaky_relu(z, alpha=0.05):
    return np.maximum(alpha * z, z)

# %%
plt.figure(figsize=(11,4))

plt.subplot(1, 2, 1)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 5], 'k-', linewidth=1)
# Plot
plt.plot(z, leaky_relu(z, 0.05), 'b-', linewidth=2)
plt.plot([-5,5], [0,0], 'k-')
plt.plot([0,0], [-0.5, 5], 'k-')
plt.grid(True)
plt.title("Leaky ReLU activation function", fontsize=14)
plt.axis([-5,5,-0.5, 2])

plt.subplot(1, 2, 2)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 5], 'k-', linewidth=1)
# Plot
plt.plot(z, derivative(leaky_relu, z), "b-", linewidth=2, label="Leaky ReLU")
plt.grid(True)
plt.title("Derivative", fontsize=14)
plt.axis([-5,5,-0.05, 1.2])
plt.show()

# %% [markdown]
# ### How to use it with Keras and TensorFlow 2

# %%
from tensorflow.keras.layers import LeakyReLU, Dense

leaky_relu = LeakyReLU(alpha=0.01)
Dense(10, activation=leaky_relu)

# %% [markdown]
# ## 5. Parametric leaky ReLUÂ (PReLU)
# 
# please check out the [article](https://bindichen.medium.com/7-popular-activation-functions-you-should-know-in-deep-learning-and-how-to-use-them-with-keras-and-27b4d838dfe6)

# %% [markdown]
# ### How to use it with Keras and TensorFlow 2

# %%
from tensorflow.keras.layers import PReLU, Dense

para_relu = PReLU()
Dense(10, activation=para_relu)

# %% [markdown]
# ## 6. Exponential LinearÂ Unit (ELU)

# %%
def elu(z, alpha=1):
    return np.where(z < 0, alpha * (np.exp(z) - 1), z)

# %%
plt.figure(figsize=(11,4))

plt.subplot(1,2,1)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 5], 'k-', linewidth=1)
# Plot
plt.plot(z, elu(z), 'b-', linewidth=2)
plt.plot([-5, 5], [0, 0], 'k-')
plt.plot([-5, 5], [-1, -1], 'k--')
plt.plot([0, 0], [-2.2, 3.2], 'k-')
plt.grid(True)
plt.title("ELU activation function", fontsize=14)
plt.axis([-5, 5, -2.2, 3.2])

plt.subplot(1,2,2)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 5], 'k-', linewidth=1)
# Plot
plt.plot(z, derivative(elu, z), "b-", linewidth=2, label="ELU")
plt.grid(True)
plt.title("Derivative", fontsize=14)
plt.axis([-5, 5, -2.2, 3.2])
plt.show()

# %% [markdown]
# ### How to use it with Keras and TensorFlow 2

# %%
from tensorflow.keras.layers import Dense


Dense(10, activation='elu')

# %%
import tensorflow as tf
from tensorflow.keras.activations import elu

z = tf.constant([-20, -1, 0, 1.2], dtype=tf.float32)
output = elu(z, alpha=1)
output.numpy()

# %% [markdown]
# ## 7. Scaled Exponential Linear UnitÂ (SELU)

# %%
from scipy.special import erfc

# alpha and scale to self normalize with mean 0 and standard deviation 1
# (see equation 14 in the paper):
alpha_0_1 = -np.sqrt(2 / np.pi) / (erfc(1/np.sqrt(2)) * np.exp(1/2) - 1)
scale_0_1 = (1 - erfc(1 / np.sqrt(2)) * np.sqrt(np.e)) * np.sqrt(2 * np.pi) * (2 * erfc(np.sqrt(2))*np.e**2 + np.pi*erfc(1/np.sqrt(2))**2*np.e - 2*(2+np.pi)*erfc(1/np.sqrt(2))*np.sqrt(np.e)+np.pi+2)**(-1/2)

# %%
alpha_0_1

# %%
scale_0_1

# %%
def selu(z, scale=scale_0_1, alpha=alpha_0_1):
    return scale * elu(z, alpha)

# %%
plt.figure(figsize=(11,4))

plt.subplot(121)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 5], 'k-', linewidth=1)
plt.plot([-5, 5], [-1.758, -1.758], 'k--', linewidth=1)
# Plot
plt.plot(z, selu(z), 'b-', linewidth=2)
plt.grid(True)
plt.title("SELU activation function", fontsize=14)
plt.axis([-5, 5, -2.2, 3.2])

plt.subplot(122)
# coordinate 
plt.plot([-7, 7], [0, 0], 'k-', linewidth=1)
plt.plot([0, 0], [-2.2, 5], 'k-', linewidth=1)
# Plot
plt.plot(z, derivative(selu, z), "b-", linewidth=2, label="SELU")
plt.grid(True)
plt.title("Derivative", fontsize=14)
plt.axis([-5, 5, -2.2, 3.2])
plt.show()

# %% [markdown]
# ### How to use it with Keras and TensorFlow 2

# %%
from tensorflow.keras.layers import Dense

Dense(10, activation='relu', kernel_initializer='lecun_normal')

# %%


