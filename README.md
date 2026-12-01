# Implementation-of-K-Means-Clustering-for-Customer-Segmentation

## AIM:
To write a program to implement the K Means Clustering for Customer Segmentation.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required Python libraries and load the Mall Customers dataset.



2. Select Annual Income and Spending Score as the features for customer segmentation.



3. Initialize the K-Means algorithm with five clusters, train the model and assign each customer to the nearest cluster centroid.



4. Visualize the customer clusters and centroids, analyze the customer distribution and predict the cluster of a new customer. 

## Program:
```
/*
Program to implement the K Means Clustering for Customer Segmentation.
Developed by: KEERTHANA M
RegisterNumber: 212225040185 
*/
```
```

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from google.colab import files

uploaded = files.upload()

dataset = pd.read_csv('Mall_Customers.csv')
dataset.head()
X = dataset[['Annual Income (k$)',
             'Spending Score (1-100)']].values

print(X[:5])
plt.scatter(X[:, 0], X[:, 1], color='blue')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Before Clustering')
plt.show()
kmeans = KMeans(n_clusters=5,
                random_state=42,
                n_init=10)

y_kmeans = kmeans.fit_predict(X)

print(y_kmeans)
print("Cluster Centers:")
print(kmeans.cluster_centers_)
plt.scatter(X[:, 0], X[:, 1],
            c=y_kmeans, cmap='rainbow')

plt.scatter(kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            color='black', marker='X',
            s=200, label='Centroids')

plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segmentation')
plt.legend()
plt.show()
```

## Output:
<img width="573" height="455" alt="image" src="https://github.com/user-attachments/assets/9551c85e-351f-4109-ad44-ed7f8ec3c905" />
<img width="573" height="455" alt="image" src="https://github.com/user-attachments/assets/708dab33-9a5f-4ba2-b53e-3812791f8c70" />



## Result:
Thus the program to implement the K Means Clustering for Customer Segmentation is written and verified using python programming.
