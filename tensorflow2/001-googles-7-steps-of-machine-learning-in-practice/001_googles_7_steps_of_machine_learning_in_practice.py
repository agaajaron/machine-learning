# %% [markdown]
# # The Google's 7 steps of Machine Learning in practice
# 
# This is a notebook for the medium article [The Google's 7 step of Machine Learning in Practice: a TensorFlow example for structured data](https://towardsdatascience.com/the-googles-7-steps-of-machine-learning-in-practice-a-tensorflow-example-for-structured-data-96ccbb707d77)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)
# 

# %% [markdown]
# ## Define the question
# Data: [Titanic Dataset from Kaggle](https://www.kaggle.com/c/titanic/overview). 
# 
# Let's pretend that we've been asked to create a system that predicts survival on the Titanic.

# %% [markdown]
# ## 1. Gathering data
# Let's import some libraries and load data to get started!

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# %matplotlib inline

# %% [markdown]
# Let's start by reading in the CSV file into a pandas DataFrame.
# 
# **Note:** the test.csv from Kaggle doesn't come with source of truth (No Survived column).
# 
# Both the train.csv and test.csv we are using in this notebook are random shuffled and splited from the original train.csv

# %%
df_train_raw = pd.read_csv('data/titanic/train.csv')
df_test_raw = pd.read_csv('data/titanic/test.csv')

# %%
df_train_raw.head()

# %% [markdown]
# ## 2. Preparing data with Exploratory Data Analysis (EDA)
# 
# Let's begin some exploratory data analysis! We'll start by checking out missing data!

# %% [markdown]
# ### 2.1 Missing data
# 
# We can use seaborn to create a simple heatmap to see where we are missing data!

# %%
sns.heatmap(df_train_raw.isnull(), 
            yticklabels=False, 
            cbar=False, 
            cmap='viridis')

# %% [markdown]
# Age, Cabin and Embarked have missing values
# 
# Let's continue on by visualizing some more of the data! 

# %%
sns.countplot(x='Survived', data=df_train_raw, palette='RdBu_r')

# %%
sns.countplot(x='Survived', 
              hue='Sex', 
              data=df_train_raw,
              palette='RdBu_r')

# %%
sns.countplot(x='Survived',
              hue='Pclass', 
              data=df_train_raw,
              palette='rainbow')

# %%
sns.distplot(df_train_raw['Age'].dropna(),
             kde=True,
             color='darkred',
             bins=30)

# %%
df_train_raw['Age'].hist(bins=30,color='darkred',alpha=0.7)

# %%
sns.countplot(x='SibSp',data=df_train_raw)

# %%
df_train_raw['Fare'].hist(color='green', 
                          bins=40, 
                          figsize=(8,4))

# %% [markdown]
# ### 2.2 Data Cleaning
# We want to fill in missing age data instead of just dropping the missing age data rows. One way to do this is by filling in the mean age of all the passengers (imputation).

# %%
sns.boxplot(x='Pclass',
            y='Age',
            data=df_train_raw,
            palette='winter')

# %% [markdown]
# We can see the wealthier passengers in the higher classes tend to be older, which makes sense. We'll use these average age values to impute based on Pclass for Age.

# %%
def impute_age(cols):
    Age = cols[0]
    Pclass = cols[1]
    
    if pd.isnull(Age):
        if Pclass == 1:
            return 37
        elif Pclass == 2:
            return 29
        else:
            return 24
    else:
        return Age

# %% [markdown]
# Now apply that function and check if it works

# %%
train_copy = df_train_raw.copy() # For test only
train_copy['Age'] = train_copy[['Age','Pclass']].apply(impute_age, axis=1)

# %% [markdown]
# Now let's check that heat map again!

# %%
sns.heatmap(train_copy.isnull(),yticklabels=False,cbar=False,cmap='viridis')

# %% [markdown]
# Great! Let's go ahead

# %% [markdown]
# ## Converting Categorical Features 
# 
# We'll need to convert categorical features to one-hot encoding! Otherwise our machine learning algorithm won't be able to directly take in those features as inputs.

# %%
df_train_raw.info()

# %%
def preprocessing(df):

    dfresult = pd.DataFrame()
    
    # Let's keep features in the original order

    # Pclass -> one-hot encoding
    pclass = pd.get_dummies(df['Pclass'])
    pclass.columns = ['Pclass_' + str(x) for x in pclass.columns ]
    dfresult = pd.concat([dfresult, pclass],axis = 1)

    # Sex -> one-hot encoding
    sex = pd.get_dummies(df['Sex'])
    dfresult = pd.concat([dfresult,sex],axis = 1)

    # Age -> replace with imputation
    dfresult['Age'] = df[['Age','Pclass']].apply(impute_age,axis=1)

    # SibSp, Parch, Fare
    dfresult['SibSp'] = df['SibSp']
    dfresult['Parch'] = df['Parch']
    dfresult['Fare'] = df['Fare']

    # Embarked -> one-hot encoding
    embarked = pd.get_dummies(df['Embarked'],dummy_na=True)
    embarked.columns = ['Embarked_' + str(x) for x in embarked.columns]
    dfresult = pd.concat([dfresult, embarked],axis = 1)

    return dfresult

# %%
x_train = preprocessing(df_train_raw)
y_train = df_train_raw['Survived'].values

x_test = preprocessing(df_test_raw)
y_test = df_test_raw['Survived'].values

print("x_train.shape =", x_train.shape )
print("x_test.shape =", x_test.shape )

# %%
x_train.head()

# %% [markdown]
# Great! Our data is ready for our model!

# %% [markdown]
# ## 3. Choose a model
# 
# Usually there are three ways of modeling using APIs of Keras. 
# 
# Here we take the simplest way: sequential modeling using function Sequential().

# %%
import tensorflow as tf 
from tensorflow.keras import models, layers

tf.keras.backend.clear_session()

model = models.Sequential()
model.add(layers.Dense(10,activation = 'relu',input_shape=(13,)))
model.add(layers.Dense(20,activation = 'relu' ))
model.add(layers.Dense(1,activation = 'sigmoid' ))

model.summary()

# %% [markdown]
# ## 4. Training
# 
# Let's configure modle using `model.compile`
# 
# There are three ways for model training. Here we introduce the simplest way: using internal function fit.

# %%
# Convert dataframe data into np array
x_train = np.asarray(x_train)
y_train = np.asarray(y_train)

# Get around with KMP duplicate issue
import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

# Use binary cross entropy loss function for binary classification
model.compile(optimizer='sgd',
            loss='binary_crossentropy',
            metrics=['accuracy'])

history = model.fit(x_train,y_train,
                    batch_size= 64,
                    epochs= 30,
                    validation_split=0.2
                   )

# %% [markdown]
# ## 5. Model Evaluation

# %%
# %matplotlib inline
# %config InlineBackend.figure_format = 'svg'

def plot_metric(history, metric):
    train_metrics = history.history[metric]
    val_metrics = history.history['val_'+metric]
    epochs = range(1, len(train_metrics) + 1)
    plt.plot(epochs, train_metrics, 'bo--')
    plt.plot(epochs, val_metrics, 'ro-')
    plt.title('Training and validation '+ metric)
    plt.xlabel("Epochs")
    plt.ylabel(metric)
    plt.legend(["train_"+metric, 'val_'+metric])
    plt.show()

# %%
plot_metric(history,"loss")


# %%
plot_metric(history,"accuracy")

# %%
# Run against test dataset

x_test = np.asarray(x_test)
y_test = np.asarray(y_test)
model.evaluate(x = x_test,y = y_test)

# %% [markdown]
# ## 6. Hyperparameter tuning
# 
# Let's use tensorboard hparams for hyperparameter tuning

# %%
# Load the TensorBoard notebook extension
# %load_ext tensorboard

# %%
# Clear any logs from previous runs
# !rm -rf ./logs/

# %%
# Import the TensorBoard HParams plugin:
from tensorboard.plugins.hparams import api as hp

# %%
HP_NUM_UNITS_ONE = hp.HParam('num_units_one', hp.Discrete([5, 10, 20]))
HP_NUM_UNITS_TWO = hp.HParam('num_units_two', hp.Discrete([10, 20, 40]))
HP_OPTIMIZER = hp.HParam('optimizer', hp.Discrete(['adam', 'sgd']))

METRIC_ACCURACY = 'accuracy'

with tf.summary.create_file_writer('logs/hparam_tuning').as_default():
  hp.hparams_config(
    hparams=[HP_NUM_UNITS_ONE, HP_NUM_UNITS_TWO, HP_OPTIMIZER],
    metrics=[hp.Metric(METRIC_ACCURACY, display_name='Accuracy')],
  )

# %%
def train_test_model(hparams):
  model = tf.keras.models.Sequential()
  model.add(layers.Dense(hparams[HP_NUM_UNITS_ONE], activation = 'relu',input_shape=(13,)))
  model.add(layers.Dense(hparams[HP_NUM_UNITS_TWO],activation = 'relu' ))
  model.add(layers.Dense(1,activation = 'sigmoid' ))
  model.compile(
      optimizer=hparams[HP_OPTIMIZER],
      loss='binary_crossentropy',
      metrics=['accuracy'],
  )

  model.fit(x_train, y_train, epochs=30) 
  _, accuracy = model.evaluate(x_test, y_test)
  return accuracy

# %%
def run(run_dir, hparams):
  with tf.summary.create_file_writer(run_dir).as_default():
    hp.hparams(hparams)  # record the values used in this trial
    accuracy = train_test_model(hparams)
    tf.summary.scalar(METRIC_ACCURACY, accuracy, step=1)

# %%
session_num = 0

for num_units_one in HP_NUM_UNITS_ONE.domain.values:
  for num_units_two in HP_NUM_UNITS_TWO.domain.values:
    for optimizer in HP_OPTIMIZER.domain.values:
      hparams = {
          HP_NUM_UNITS_ONE: num_units_one,
          HP_NUM_UNITS_TWO: num_units_two,
          HP_OPTIMIZER: optimizer,
      }
      run_name = "run-%d" % session_num
      print('>> Starting trial: %s' % run_name)
      print({h.name: hparams[h] for h in hparams})
      run('logs/hparam_tuning/' + run_name, hparams)
      session_num += 1

# %% [markdown]
# ### Visualize the results in TensorBoardâ€™s HParams plugin
# Open your terminal, and cd into your project, then run `tensorboard --logdir logs/hparam_tuning`
# 
# Please refer to medium article for the details

# %% [markdown]
# ## 7. Prediction

# %%
model.predict(x_test[0:10])

# %%
model.predict_classes(x_test[0:10])

# %% [markdown]
# ### Save model

# %%
model.save('data/keras_model.h5')

del model  # Deleting current model

# Identical to the previous one
model = models.load_model('data/keras_model.h5')
model.evaluate(x_test,y_test)

# %% [markdown]
# ## That's it
# 
# Thanks for reading
# 
# This is a notebook for the medium article [The Google's 7 step of Machine Learning in Practice: a TensorFlow example for structured data](https://towardsdatascience.com/the-googles-7-steps-of-machine-learning-in-practice-a-tensorflow-example-for-structured-data-96ccbb707d77)
# 
# Please check out article for instructions

# %%


