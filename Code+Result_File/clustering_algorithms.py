from sklearn.cluster import DBSCAN
from sklearn.cluster import SpectralClustering
from sklearn.cluster import OPTICS
import numpy as np



#Clustering Algorithms


#==============================================================================================
# DBSCAN (Density-Based Spatial Clustering of Applications with Noise)   #1

def dbscan_clustering_algorithm(t_eps ,the_min_samples,data):
    

    #eps :  #This parameter defines the maximum distance between two points for them to be considered as neighbors. 
            #Points within ε distance of each other are considered directly reachable
            
    #min_samples :      #This parameter specifies the minimum number of samples that a neighborhood must contain in order to consider a point as the core of a cluster. 
                        #Usually less than or equal to 5 is chosen

    dbscan = DBSCAN(eps=t_eps, min_samples=the_min_samples,metric='precomputed')
    clusters = dbscan.fit_predict(data)
    return clusters


def get_samples_per_cluster_indices(labels):
    clusters = {}
    for label in set(labels):
        indices = np.where(labels == label)[0]
        clusters[label] = indices
    return clusters




#=====================================================================================
#OPTICS (Ordering Points To Identify the Clustering Structure)  #2
def optics_clustering_algorithm(t_min_samples,t_min_cluster_size,data):
    # min_samples: The minimum number of samples in a neighborhood for a point to be considered as a core point.
    # min_cluster_size: The minimum number of samples in a cluster. Any cluster with fewer samples than this value will be considered as noise or labeled as -1.
    clustering = OPTICS(min_samples = t_min_samples, min_cluster_size = t_min_cluster_size,metric='precomputed')
    clustering.fit(data)
    return clustering.labels_




#=============================================================================================

# Spectral Clustering   #3

#Define parameters
#n_clusters                       # Num of Clusters
#affinity                         # The method for calculating similarity between data ,  'nearest_neighbors': Calculates similarity using k nearest neighbors.
#n_neighbors                      # The number of nearest neighbors to be used for the similarity calculation.


def get_teams(labels):
    samples_per_label = {}
    for i, label in enumerate(labels):
        if label not in samples_per_label:
            samples_per_label[label] = []
        samples_per_label[label].append(i)
    values_list = list(samples_per_label.items())  
    return values_list


def spectral_clustering_algorithm(data, n_clusters, affinity, n_neighbors):
    spectral_model = SpectralClustering(n_clusters=n_clusters, affinity=affinity, n_neighbors = n_neighbors)
    labels = spectral_model.fit_predict(data)
    return labels