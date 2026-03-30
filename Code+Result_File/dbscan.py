# Import necessary libraries
from sklearn.cluster import DBSCAN
import numpy as np



def custom_metric(i, j, lambda_, rho, d):
    """
    Custom metric combining normalized correlation and distance metrics.
    """
    return lambda_ * rho[i, j] + (1 - lambda_) * d[i, j]


def function_custom_distance_matrix(d_matrix,lambda_,rho_matrix,X):
    custom_distance_matrix = np.zeros_like(d_matrix)
    for i in range(len(X)):
        for j in range(len(X)):
            custom_distance_matrix[i, j] = custom_metric(i, j, lambda_, rho_matrix, d_matrix)
    return  custom_distance_matrix


def new_dbscan_algorithm(c_distance_matrix,eps,min_samples):
    # Define the clustering model
    dbscan = DBSCAN(eps=eps,                 # eps: maximum distance between two samples for them to be considered as in the same neighborhood
                min_samples=min_samples,     # min_samples: minimum number of samples in a neighborhood for a point to be considered as a core point
                metric='precomputed')        # metric='precomputed' tells DBSCAN that we will provide the distance matrix

    # Train the model
    dbscan.fit(c_distance_matrix)

    # Retrieve the cluster labels assigned by DBSCAN
    labels = dbscan.labels_
    #print(f"Predicted clusters: \n{labels}\nShape: {labels.shape}")
    return labels


def get_samples_per_cluster_indices(labels):
    clusters = {}
    for label in set(labels):
        indices = np.where(labels == label)[0]
        clusters[label] = indices
    return clusters

