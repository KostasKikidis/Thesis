from sklearn.cluster import OPTICS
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


def new_optics_algorithm(min_samples,c_distance_matrix):
    # Define the clustering model
    optics = OPTICS(min_samples=min_samples, metric='precomputed')                                            # min_samples: minimum number of samples in a neighborhood for a point to be considered as a core point
                                                                                                              # metric='precomputed' tells OPTICS that we will provide the distance matrix
    # Train the model
    optics.fit(c_distance_matrix)

    # Retrieve the cluster labels assigned by OPTICS
    optics_labels = optics.labels_

    return optics_labels

 

def get_samples_per_cluster_indices(labels):
    clusters = {}
    for label in set(labels):
        indices = np.where(labels == label)[0]
        clusters[label] = indices
    return clusters