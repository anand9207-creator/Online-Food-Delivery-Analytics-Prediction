import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import chi2

from itertools import product
from scipy.stats import chi2_contingency
import shap
pip install shap
df  =pd.read_csv('onlinedeliverydata.csv')
df
df.info()
df.shape
df.describe()
df.isnull().sum().any()# Group the column based on the question
influence = ['Ease and convenient','Time saving', 'More restaurant choices', 'Easy Payment option',
       'More Offers and Discount', 'Good Food quality', 'Good Tracking system']

not_purchase = ['Self Cooking', 'Health Concern', 'Late Delivery', 'Poor Hygiene',
       'Bad past experience', 'Unavailability', 'Unaffordable']

cancelation = ['Long delivery time', 'Delay of delivery person getting assigned',
       'Delay of delivery person picking up food', 'Wrong order delivered',
       'Missing item', 'Order placed by mistake']

delivery = ['Influence of time',
       'Order Time', 'Maximum wait time', 'Residence in busy location',
       'Google Maps Accuracy', 'Good Road Condition', 'Low quantity low time',
       'Delivery person ability', 'Less Delivery time', 'Number of calls', 'Politeness']

food = ['High Quality of package', 'Freshness ', 'Temperature', 'Good Taste ', 'Good Quantity']
# Make all value lower
for i in df.columns:
    try:
        df[i] = df[i].str.lower()
    except:
        pass

# Replace the string value to number
df = df.replace(['no income', 'below rs.10000', '10001 to 25000', '25001 to 50000', 'more than 50000'], ['0', '<10k', '10k-25k', '25k-50k', '>50k'])
df = df.replace(['yes', 'no', 'maybe'], [1, 0, 2])
df = df.replace(['strongly disagree', 'disagree', 'neutral', 'agree', 'strongly agree'], [1,2,3,4,5])
df = df.replace(['unimportant', 'slightly important','important', 'moderately important', 'very important'], [1,2,3,4,5])



plt.hist(df['Age'])
plt.axvline(x=df['Age'].mean(),color='red')
plt.axvline(x=df['Age'].median(),color='yellow',ls='--', lw=2)

custom_lines = [Line2D([0], [0], color='red', lw=2),
                Line2D([0], [0], color='yellow', lw=2, ls='--')]
plt.legend(custom_lines, [f"Mean:{round(df['Age'].mean(),2)}", f"Median:{round(df['Age'].median(),2)}"])
plt.title('Age Distribution')
plt.show()
