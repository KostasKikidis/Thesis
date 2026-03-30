from sklearn.cluster import SpectralClustering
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




def new_spectral_clustering(the_num_of_clusters,c_distance_matrix):
    # Define the clustering model
    spectral_clustering = SpectralClustering(n_clusters=the_num_of_clusters, affinity='precomputed')

    # Train the model
    spectral_clustering.fit(c_distance_matrix)

    # Retrieve the cluster labels assigned by Spectral Clustering
    spectral_labels = spectral_clustering.labels_

    return spectral_labels


def get_samples_per_cluster_indices(labels):
    clusters = {}
    for label in set(labels):
        indices = np.where(labels == label)[0]
        clusters[label] = indices
    return clusters
