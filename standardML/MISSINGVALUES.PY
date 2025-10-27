import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

placement_data = pd.read_csv('C:/Users/Admin/Documents/MACHINE LEARNING/Placement_Dataset.csv')

print(placement_data.head())

print(placement_data.shape)

print(placement_data.isnull().sum())

#analyze salary data
fig, ax = plt.subplots(figsize=(8,8))
sns.displot(placement_data.salary)
plt.show()

#Replace missing values with median value

placement_data['salary'].fillna(placement_data['salary'].median(), inplace = True)

print(placement_data.isnull().sum())
#dropping missing values 
#placement_data = placement_data.dropna(how ='any')