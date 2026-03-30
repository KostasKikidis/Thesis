#Import Libraries
import pandas as pd 
import math
import matplotlib.pyplot as plt
import random
import numpy as np
import struct
from dbscan import *
from optics import *
from spectral_clustering import *



#Preparing Data

N=30
R_distance = 6371  
m = 0.0174532925
L=3
M = int(0.3*N)
p = 1.2
c = 0.9
c_t = 0.05
flag = True
T =200
#====================
# lines_from_dataset : Contains all the file data
# training_set : Contains first T/2 
# test_set :  Contains the rest T/2 
# mean_demand_lst : Contains mean demands for stores
# correlation_matrix : Calculated using the training set and after normalization, 
#  the values are in the interval [0,1] . Τhe dimension are NxN 
# lat_and_long_lst : Α list of the latitude and longitude for each store
# all_stores_pairs_and_distance :Contains all pairs of stores and the distance between them
#  the distance after normalization is in the interval [0.0,1.0]


#==================================================
#Read Exel File
df = pd.read_excel('dataset.xlsx')

lines_from_dataset = []

for index, row in df.iterrows():
    lines_from_dataset.append(row.tolist())




# Training Set Implementation

training_set = []  # first T/2
test_set = []      # the rest T/2

for sublist in lines_from_dataset: 
    training_set.append(sublist[4:369])  




# For D__max
def maximum_value_in_nested_lists(list_of_lists):
    maximum = float('-inf')  
    for sublist in list_of_lists:
        for element in sublist:
            if element > maximum:
                maximum = element
    return maximum


D__max = int(maximum_value_in_nested_lists(training_set))





# Test Set Implementation

def extract_fourth_element(lst):
    new_list = []
    for sublist in lst:
        if len(sublist) >= 4:  
            new_list.append(sublist[3])  
    return new_list



for sublist in lines_from_dataset: 
    test_set.append(sublist[373:])  


# List with mean demands
mean_demand_lst = extract_fourth_element(lines_from_dataset)    


#=======================================================
#=======================================================


# Calculate Correlation Matrix

data_array = np.array(training_set)

correlation_matrix = np.corrcoef(data_array)




# Normalize Correlation Matrix   [0,1]

lngth_cor_matrix  = len(correlation_matrix)

for n in range(lngth_cor_matrix):
    for g in range(lngth_cor_matrix):
        correlation_matrix[n][g] = ((correlation_matrix[n][g]+1)/2)



#===========================================================================
#===========================================================================





# Α list of the latitude and longitude for each store
lat_and_long_lst = []
for i in range(N):             
    if i < len(lines_from_dataset): 
        lat_and_long_lst.append([lines_from_dataset[i][1], lines_from_dataset[i][2]])
    





# Create Distance Matrix

def calculate_distance(lat_i, lat_j, long_i, long_j):
    d_lat =(lat_j-lat_i)*m
    d_long =(long_j-long_i)*m
    dist_formula = (math.sin(0.5 * d_lat) ** 2) + (math.cos(lat_j * m)) * (math.cos(lat_i * m)) * (math.sin(0.5 * d_long) ** 2)
    t_ij = 2 * R_distance * math.asin(math.sqrt(dist_formula))
    return t_ij



def all_pairs_and_distance_method(lst):
    temp_v = len(lst)
    all_pairs_lst = []
    for i in range(temp_v):
        lat_i = lst[i][0]
        long_i = lst[i][1]
        for j in range(temp_v):
            if i==j:
                continue
            all_pairs_lst.append([i,j,calculate_distance(lat_i ,lst[j][0],long_i , lst[j][1])])

    return all_pairs_lst

all_stores_pairs_and_distance = all_pairs_and_distance_method(lat_and_long_lst)





#Normalize Distance Matrix

#Find d_min
d_min_element=min(all_stores_pairs_and_distance, key=lambda x: x[2])
d_min = d_min_element[2]

#Find d_max
d_max_element=max(all_stores_pairs_and_distance, key=lambda x: x[2])
d_max = d_max_element[2]

#Normalize distances for each pair of stores [0.0,1.0]
for i in range(len(all_stores_pairs_and_distance)):
    
    all_stores_pairs_and_distance[i][2] = (all_stores_pairs_and_distance[i][2]-d_min)/(d_max-d_min)
    


#For Clustering Algorithms

def function_for_distance_square_matrix(d_matrix):

    matrix = np.zeros((N, N))
    for f in d_matrix:
        store_i = f[0]
        store_j = f[1]
        distance_i_j = f[2]    
        matrix[store_i][store_j]=distance_i_j
    for i in range(N):
        matrix[i][i]=0.0
    return matrix    




# For Clustering Objective Value


def extract_distances(l_lst):
    distances = [[0]*len(l_lst)]*len(l_lst)
    for a in l_lst:
        i=a[0]
        j=a[1]
        d=a[2]
        distances[i][j]=d
    return distances    



def clustering_objective_value(cluster_lst,lamda):
    obj_value = 0.0
    distances = extract_distances(all_stores_pairs_and_distance)
    for k in range(len(cluster_lst)):
        g_k = cluster_lst[k]
        for j in g_k:
            for i in g_k:
                obj_value=obj_value+lamda*(correlation_matrix[i][j])+((1-lamda)*(distances[i][j]))
    return obj_value



#===========================================================================================================
#===========================================================================================================







# Find num of bits 
def find_n_bits(k):
    n = 0
    while not(2**(n-1) < k and k<=2**n):
        n += 1
    return n



#============================================================================
#Convert Float to Binary

def float_to_integer(float_num, n_bits, Umin, Umax):
    # Scale the float number to fit within the range [0, 1]
    scaled_value = (float_num - Umin) / (Umax - Umin)
    # Convert the scaled value to an integer within the range [0, 2**n_bits - 1]
    scaled_int = int(scaled_value * (2**n_bits - 1))
    return scaled_int
 
def integer_to_binary(int_representation, n_bits):
    # Convert integer to binary string with n_bits length
    binary_str = bin(int_representation)[2:].zfill(n_bits)
    return binary_str

#===================================================================================



#Convert Binary to Float


def binary_to_integer(binary_str, n_bits, Umin, Umax):
    # Ensure binary string is n_bits long
    binary_str = binary_str.zfill(n_bits)
    # Convert binary string to integer
    int_representation = int(binary_str, 2)
    return int_representation
 
def integer_to_float(int_representation, n_bits, Umin, Umax):
    # Use the provided formula to convert the integer to a float
    float_number = Umin + int_representation * (Umax - Umin) / (2**n_bits - 1)
    return float_number
 
#=====================================================================================




n_bits_lst = [12,14,10,15]


# This function gives us the binary representation of the decision vector

def binary_representation_of_a_decision_vector(each_decision_vector_lst,L,M,D__max):
    binary_lst = []
    binary_digits_lst = []
    counter=0
    e = 0.001
    # X1
    x_1 = each_decision_vector_lst[0]
    u_min_x_1 = 0.5
    u_max_x_1 = L+0.5
    m_x_1 = int(u_max_x_1-u_min_x_1)
    k_x_1 = int(1+(m_x_1/e))
    n_x_1 = find_n_bits(k_x_1)
    int_representation_X_1 = float_to_integer(x_1, n_x_1, u_min_x_1, u_max_x_1)
    binary_representation_X_1 = integer_to_binary(int_representation_X_1, n_x_1)
    binary_lst.append(binary_representation_X_1)
    
    # X2
    x_2 = each_decision_vector_lst[1]
    u_min_x_2 = 0.5
    u_max_x_2 = M+0.5
    m_x_2 = int(u_max_x_2-u_min_x_2)
    k_x_2 = int(1+(m_x_2/e))
    n_x_2 = find_n_bits(k_x_2)
    int_representation_X_2 = float_to_integer(x_2, n_x_2, u_min_x_2, u_max_x_2)
    binary_representation_X_2 = integer_to_binary(int_representation_X_2, n_x_2)
    binary_lst.append(binary_representation_X_2)
    
    # X3
    x_3 = each_decision_vector_lst[2]
    u_min_x_3 = 0.0
    u_max_x_3 = 1.0
    m_x_3 = int(u_max_x_3-u_min_x_3)
    k_x_3 = int(1+(m_x_3/e))
    n_x_3 = find_n_bits(k_x_3)
    int_representation_X_3 = float_to_integer(x_3, n_x_3, u_min_x_3, u_max_x_3)
    binary_representation_X_3 = integer_to_binary(int_representation_X_3, n_x_3)
    binary_lst.append(binary_representation_X_3)
    
    # Each Qi
    for i in range(3,len(each_decision_vector_lst)):
        q_i = each_decision_vector_lst[i]
        u_min_q_i = 0
        u_max_q_i = D__max
        m_q_i = int(u_max_q_i-u_min_q_i)
        k_q_i = int(1+(m_q_i/e))
        n_q_i = find_n_bits(k_q_i)
        int_representation_Q_i = float_to_integer(q_i, n_q_i, u_min_q_i, u_max_q_i)
        binary_representation_Q_i= integer_to_binary(int_representation_Q_i, n_q_i)
        binary_lst.append(binary_representation_Q_i)
        
    counter+=1
    
    for binary_string in binary_lst:
        binary_digits_lst.extend([int(digit) for digit in binary_string if digit in '01'])
    
    return binary_digits_lst



#This function takes the sequence of bits of each decision vector and creates strings with the first n bits according to how many bits correspond to each component of the decision vector

def split_and_join(d_vector,n_lst):
    result = []
    counter = 0

    for i in range(3):
        n = n_lst[i]
        component = ''
        for j in range(counter,counter+n):
            component+=str(d_vector[j])
        counter+=n
        result.append(component)    
    n=n_lst[3]
    for i in range((len(d_vector)-counter)//n):
        component = ''
        for j in range(counter,counter+n):
            component+=str(d_vector[j])
        counter+=n    
        result.append(component)

    return result




# This function converts the binary form of the decision vector to a float representation

def float_representation_of_a_binary_decision_vector(each_binary_decision_vector_lst ,n_bits_lst):
    float_lst = []
    tmp_binary_lst = split_and_join(each_binary_decision_vector_lst,n_bits_lst)
    

    # X1
    x_1 = tmp_binary_lst[0]
    n_x_1 = n_bits_lst[0]
    u_min_x_1 = 0.5
    u_max_x_1 = L+0.5
    int_representation_X_1 = binary_to_integer(x_1,n_x_1,u_min_x_1,u_max_x_1)
    float_representation_X_1 = integer_to_float(int_representation_X_1,n_x_1,u_min_x_1,u_max_x_1)
    float_lst.append(float_representation_X_1)

    # X2
    x_2 = tmp_binary_lst[1]
    n_x_2 = n_bits_lst[1]
    u_min_x_2 = 0.5
    u_max_x_2 = M+0.5
    int_representation_X_2 = binary_to_integer(x_2,n_x_2,u_min_x_2,u_max_x_2)
    float_representation_X_2 = integer_to_float(int_representation_X_2,n_x_2,u_min_x_2,u_max_x_2)
    float_lst.append(float_representation_X_2)
    
    # X3
    x_3 = tmp_binary_lst[2]
    n_x_3 = n_bits_lst[2]
    u_min_x_3 = 0.0
    u_max_x_3 = 1.0
    int_representation_X_3 = binary_to_integer(x_3,n_x_3,u_min_x_3,u_max_x_3)
    float_representation_X_3 = integer_to_float(int_representation_X_3,n_x_3,u_min_x_3,u_max_x_3)
    float_lst.append(float_representation_X_3)

    # Each Qi
    for i in range(3,len(tmp_binary_lst)):
        q_i = tmp_binary_lst[i]
        n_q_i = n_bits_lst[3]
        u_min_q_i = 0.0
        u_max_q_i = D__max
        int_representation_Q_i = binary_to_integer(q_i,n_q_i,u_min_q_i,u_max_q_i)
        float_representation_Q_i = integer_to_float(int_representation_Q_i,n_q_i,u_min_q_i,u_max_q_i)
        float_lst.append(float_representation_Q_i)



    return float_lst







#================================================================================

# Genetic Algorithm Implementation



# I get all Qi from each decision vector
def get_Quantities(each_decision_vector_lst):
    quantities =[]
    for i in range(3,len(each_decision_vector_lst)):
        quantities.append(each_decision_vector_lst[i])
    return quantities  


# This function concerns the second policy and creates T/2 lists with R values ​​each ,  where R is the number of clusters returned by the clustering algorithm
def split_and_group(input_list, R, T):
    
    num_lists = T // 2
    

    output_lists = []
    
    for i in range(num_lists):
        start_index = i * R
        end_index = start_index + R
        sublist = input_list[start_index:end_index]
        output_lists.append(sublist)
    
    return output_lists


# This function concerns the second policy ,takes the average requests of the stores in each group and the total Qi for that week and returns the order quantities corresponding to these stores
def distribute_Qi(Xi_lst, total_weekly_Qi):
    total_demand = sum(Xi_lst)
    
    demand_percentages = []
    for md in Xi_lst:
        demand_percentages.append((md/total_demand))
    Qi_distribution = []
    for percentage in demand_percentages:
        Qi_distribution.append((total_weekly_Qi*percentage))
    return Qi_distribution


# Returns the order quantities for n stores according to the policy followed
def get_quantities_per_store(quantities_lst,ftm_lst,md_lst,T,P,policy):

    if(policy=="PA"):
        quantities = [[] for _ in range(P)]
        for i, element in enumerate(quantities_lst):
            sublist_index = i % P
            quantities[sublist_index].append(element) 
        return quantities
    elif(policy=="PB"):
        quantities = [[] for _ in range(N)]
        q = split_and_group(quantities_lst,P,T)   
        for i in range(len(q)):
            qi_per_team = q[i]
            for j in range(len(qi_per_team)):
                team = ftm_lst[j]
                qi = qi_per_team[j]
                mdemand_for_stores_in_cluster = []
                for store in team:
                    mdemand_for_stores_in_cluster.append(md_lst[store])
                d_qi_lst = distribute_Qi(mdemand_for_stores_in_cluster,qi)
                for k in range(len(team)):
                    quantities[team[k]].append(d_qi_lst[k])
        
        return  quantities



# Gets mean value from a list (for objective function)
def mean_value(lst):
    k = len(lst)
    sum = 0
    for i in lst:
        sum+=i

    return float(sum/k) 

# sum_1 , sum_2 , sum_3 , sum_4 refer to the objective function 

def sum_1(Q_lst,X_lst,p,N):
    temp_sum=0
    
    for i in range(N):
        qi_lst = Q_lst[i]
        xi_mean_demand = X_lst[i]
        min_lst = []
        for qi in qi_lst:
            min_lst.append(min(qi , xi_mean_demand))
        temp_sum +=mean_value(min_lst)
    return p*temp_sum




def sum_2(Q_lst,c,N):
    sum=0
    for i in range(N):
        tmp_lst = Q_lst[i]
        t = mean_value(tmp_lst)
        sum+=t
            
    return c*sum



def sum_3(p,c_t,G_clusters):
    d = extract_distances(all_stores_pairs_and_distance)
    sum_1=0
    f = len(G_clusters)
    for k in range(f):
        sum_2=0
        for i in G_clusters[k]:
            for j in G_clusters[k]:
                if(j<i):
                    sum_2+=d[i][j]
                    
        sum_2*=c_t
        G_k_len = len(G_clusters[k])
        if (sum_2!=0): 
            sum_2/=(((G_k_len**2)-G_k_len)/2)            
        sum_1+=p-sum_2
    return sum_1


def sum_4(Q_lst,X_lst,G_clusters):
    e_lst = []
   
    for cluster in G_clusters:
        for j in cluster:
            sum1=0
            sum2=0
            q = Q_lst[j]
            m_d = X_lst[j]
            for qi in q:
                a1 = m_d-qi
                a2 = qi-m_d
                if(a1>0):
                    sum1+=a1
                else:
                    sum1+=0
                if(a2>0):
                    sum2+=a2
                else:
                    sum2+=0
            m_value = min(sum1,sum2)
            e_lst.append(m_value)                    
    r = mean_value(e_lst)
    return r





def objective_function(p,c,c_t,Q_lst,X_lst,G_clusters,N):
    r1 = sum_1(Q_lst,X_lst,p,N)
    r2 = sum_2(Q_lst,c,N)
    r3 = sum_3(p,c_t,G_clusters)
    r4 = sum_4(Q_lst,X_lst,G_clusters)

    return r1-r2+r3*r4




# This function creates the initial population according to the policy 
def get_random_population(policy,T,size,dbscan_eps,dbscan_min_samples,optics_min_samples):
    global flag 
    if(policy=="PA"):
        print("Policy A\n")
        flag = True
        get_pl = []
        for i in range(size):
            tmp_pl = []
            r1 = random.uniform(0.5,L+0.5)
            tmp_pl.append(r1)
            r2 = random.uniform(0.5,M+0.5)
            tmp_pl.append(r2)
            r3 = random.uniform(0.0,1.0)
            tmp_pl.append(r3)
            for j in range(N*(T//2)):
                r = random.uniform(0.0,D__max)
                tmp_pl.append(r)
            get_pl.append(tmp_pl)
    elif(policy=="PB"):
        get_pl = []
        flag = False
        print("Policy B\n")
        for i in range(size):
            tmp_pl = []  
            r1 = random.uniform(0.5,L+0.5)
            tmp_pl.append(r1)
            r2 = random.uniform(0.5,M+0.5)
            tmp_pl.append(r2)
            r3 = random.uniform(0.0,1.0)
            tmp_pl.append(r3)
            if(round_to_nearest_integer(r1)==1):
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                dbscan_custom_matrix = function_custom_distance_matrix(d,r3,rho,X)
                dbscan_labels = new_dbscan_algorithm(dbscan_custom_matrix,dbscan_eps,dbscan_min_samples)
                cluster_indices = get_samples_per_cluster_indices(dbscan_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                for j in range(R*(T//2)):
                    r = random.uniform(0.0,D__max)
                    tmp_pl.append(r)
                get_pl.append(tmp_pl)
            if(round_to_nearest_integer(r1)==2):
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                optics_custom_matrix = function_custom_distance_matrix(d,r3,rho,X)
                optics_labels = new_optics_algorithm(optics_min_samples,optics_custom_matrix)
                cluster_indices = get_samples_per_cluster_indices(optics_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                for j in range(R*(T//2)):
                    r = random.uniform(0.0,D__max)
                    tmp_pl.append(r)
                get_pl.append(tmp_pl)
            if(round_to_nearest_integer(r1)==3):
                n_of_clusters = round_to_nearest_integer(r2)
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                spectral_custom_matrix = function_custom_distance_matrix(d,r3,rho,X)
                spectral_labels = new_spectral_clustering(n_of_clusters,spectral_custom_matrix)
                cluster_indices = get_samples_per_cluster_indices(spectral_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                for j in range(R*(T//2)):
                    r = random.uniform(0.0,D__max)
                    tmp_pl.append(r)
                get_pl.append(tmp_pl)

    return get_pl


def round_to_nearest_integer(num):
    return round(num)



#This function returns the population size and the population
def proccesing_population(init_decision_vector_lst):
    population_array = init_decision_vector_lst
    p_size = len(init_decision_vector_lst)
    return population_array,p_size   

# Selection : Tournament Selection

#Τhis function creates random groups of individuals from the population (each group has length tournament_size) 
# and selects the best one based on the value of the objective function. 
# in the end returns the binary representation of these individuals.
def tournament_selection(population,pl_size,tournament_size_param,dbscan_eps,dbscan_min_samples,optics_min_samples):
    tournament_size = tournament_size_param       # values are 2,5,9 
    population_size = pl_size
    selected_parents = []
    binary_selected_parents = []
    for i in range(population_size):
        tournament = random.sample(population, tournament_size)
        obj_f_values_for_tournament = []
        for each_d_vector in tournament:
            if(round_to_nearest_integer(each_d_vector[0])==1):
                #DBSCAN 
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                dbscan_custom_matrix = function_custom_distance_matrix(d,each_d_vector[2],rho,X)
                dbscan_labels = new_dbscan_algorithm(dbscan_custom_matrix,dbscan_eps,dbscan_min_samples)
                cluster_indices = get_samples_per_cluster_indices(dbscan_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(each_d_vector)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                tmp_obj_f_value = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                obj_f_values_for_tournament.append((tmp_obj_f_value,each_d_vector))
            elif (round_to_nearest_integer(each_d_vector[0])==2):
                #OPTICS 
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                optics_custom_matrix = function_custom_distance_matrix(d,each_d_vector[2],rho,X)
                optics_labels = new_optics_algorithm(optics_min_samples,optics_custom_matrix)
                cluster_indices = get_samples_per_cluster_indices(optics_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(each_d_vector)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                tmp_obj_f_value = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                obj_f_values_for_tournament.append((tmp_obj_f_value,each_d_vector))    
            elif(round_to_nearest_integer(each_d_vector[0])==3):
                #SPECTRAL CLUSTERING 
                n_of_clusters = round_to_nearest_integer(each_d_vector[1])
                if(n_of_clusters==0):
                    n_of_clusters=1
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                spectral_custom_matrix = function_custom_distance_matrix(d,each_d_vector[2],rho,X)
                spectral_labels = new_spectral_clustering(n_of_clusters,spectral_custom_matrix)
                cluster_indices = get_samples_per_cluster_indices(spectral_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(each_d_vector)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                tmp_obj_f_value = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                obj_f_values_for_tournament.append((tmp_obj_f_value,each_d_vector))

        max_value = float('-inf')  
        max_tuple = None  

        for num, lst in obj_f_values_for_tournament:
            if num > max_value:  
                max_value = num  
                max_tuple = (num, lst)
        
        selected_parents.append(max_tuple[1])

    for d_v in selected_parents:
        h = binary_representation_of_a_decision_vector(d_v,L,M,D__max)
        binary_selected_parents.append(h)
    
    return binary_selected_parents






# This function returns a list of those people that finally cross them and those people that finally not cross them

def crossover_decision(lst_1,crossover_rate):
    p_selected_for_crossover = []
    non_p_selected_for_crossover = []
    for i in range(len(lst_1)): 
        r = random.uniform(0,1)
        if r<=crossover_rate :
            p_selected_for_crossover.append(lst_1[i])
        else:
            non_p_selected_for_crossover.append(lst_1[i])            
    return p_selected_for_crossover,non_p_selected_for_crossover        



# This function calls the crossover_n_points function in order to do the crossover

def crossover_master(lst_2,lst_1,c_n):
    children_lst = []
    if len(lst_2)%2==1:
        lst_2.append(random.choice(lst_1))
    pairs = [(lst_2[i], lst_2[i+1]) for i in range(0, len(lst_2), 2)] 
    for pair in pairs:
        children_lst.append(crossover_n_points(pair[0],pair[1],c_n))   
    return children_lst  




# Crossover: n points crossover


def crossover_n_points(parent1, parent2, n):
    points = sorted(random.sample(range(1, len(parent1)), n))  # Select n unique crossover points
    children = []
    for i in range(0, len(points) + 1, 2):
        start = points[i] if i < len(points) else 0
        end = points[i + 1] if i + 1 < len(points) else len(parent1)
        if i % 2 == 0:
            child1 = parent1[:start] + parent2[start:end] + parent1[end:]
            child2 = parent2[:start] + parent1[start:end] + parent2[end:]
        else:
            child1 = parent2[:start] + parent1[start:end] + parent2[end:]
            child2 = parent1[:start] + parent2[start:end] + parent1[end:]
        children.extend([child1, child2])
    return children






# Mutation

#Τhis function takes the list of children that came from the cross and those individuals that were not selected to become parents and makes a mutation
def mutation(lst_for_mutation,non_selected_parents,mutation_rate):
   
    mutated_children_lst = []
    mutated_lst_2 = []

    for pair in lst_for_mutation:
        mutated_pair = []
        for child in pair:
            mutated_child = list(child)  
            for i in range(len(mutated_child)):
                if (random.uniform(0,1) < mutation_rate):
                    mutated_child[i] = 1 - mutated_child[i]
            mutated_pair.append(mutated_child)
        mutated_children_lst.append((mutated_pair))
    for person in non_selected_parents:
        for e in range(len(person)): 
            if (random.uniform(0,1) < mutation_rate):
                person[e] = 1 - person[e]
        mutated_lst_2.append(person)        




    
    return mutated_children_lst,mutated_lst_2






#New Population

#Τhis function returns the new population which will be used in the next generation
def new_population(population,non_s_p_lst,lst_with_mutated_children,population_size,dbscan_eps,dbscan_min_samples,optics_min_samples):
    the_best_individuals_help = []
    obj_function_values =[]
    the_best_individuals = []
    merged_lst=[]
    all_individuals = []
    individuals_help = []
    global best_function_obj_value 
    global best_clustering_obj_value 
    

    for i in range(len(population)):
        all_individuals.append(population[i])

    for j in range(len(lst_with_mutated_children)):
        individuals_help.append(lst_with_mutated_children[j][0])
        individuals_help.append(lst_with_mutated_children[j][1])
    
    for i in individuals_help:
        all_individuals.append(float_representation_of_a_binary_decision_vector(i,n_bits_lst))

    for i in range(len(non_s_p_lst)):
        all_individuals.append(non_s_p_lst[i])

    for g in all_individuals:
        if(round_to_nearest_integer(g[0])==1):
                #DBSCAN 
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                dbscan_custom_matrix = function_custom_distance_matrix(d,g[2],rho,X)
                dbscan_labels = new_dbscan_algorithm(dbscan_custom_matrix,dbscan_eps,dbscan_min_samples)
                cluster_indices = get_samples_per_cluster_indices(dbscan_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(g)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                tmp_obj_f_value = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                tmp_c_obj_value = clustering_objective_value(final_teams,g[2])
                merged_lst.append(("DBSCAN" ,g ,tmp_obj_f_value,tmp_c_obj_value,g[2]))
        elif (round_to_nearest_integer(g[0])==2):
                #OPTICS 
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                optics_custom_matrix = function_custom_distance_matrix(d,g[2],rho,X)
                optics_labels = new_optics_algorithm(optics_min_samples,optics_custom_matrix)
                cluster_indices = get_samples_per_cluster_indices(optics_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(g)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                tmp_obj_f_value = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                tmp_c_obj_value = clustering_objective_value(final_teams,g[2])
                merged_lst.append(("OPTICS" ,g ,tmp_obj_f_value,tmp_c_obj_value,g[2]))  
        elif(round_to_nearest_integer(g[0])==3):
                #SPECTRAL CLUSTERING 
                n_of_clusters = round_to_nearest_integer(g[1])
                if(n_of_clusters==0):
                    n_of_clusters=1
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                spectral_custom_matrix = function_custom_distance_matrix(d,g[2],rho,X)
                spectral_labels = new_spectral_clustering(n_of_clusters,spectral_custom_matrix)
                cluster_indices = get_samples_per_cluster_indices(spectral_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(g)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                tmp_obj_f_value = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                tmp_c_obj_value = clustering_objective_value(final_teams,g[2])
                merged_lst.append(("SPECTRAL CLUSTERING" ,g ,tmp_obj_f_value,tmp_c_obj_value,g[2]))


      

          
    #Sort
    s_lst_1 = sort_tuples_by_third_element(merged_lst)
    the_best_individuals_help = s_lst_1[:population_size]
    
    

    best_individual_final = the_best_individuals_help[0]

    
    for f in range(len(the_best_individuals_help)):
        the_best_individuals.append(the_best_individuals_help[f][1]) 
    
    return the_best_individuals,best_individual_final



def sort_tuples_by_third_element(lst):
    sorted_list = sorted(lst, key=lambda x: x[2], reverse=True)
    return sorted_list



def reverse(lst):
    return lst[::-1]       




#Main Genetic Algorithm


#dbscan_eps: 0.025 
#dbscan_min_samples: data dimensions+1 (>=3)
#optics_min_samples: 2*dimensions (>=4)
#crossover rate : 0.25,0.5,0.75
#mutation rate : 0.25,0.5,0.75


def genetic_algorithm(generations,the_policy,the_T,the_size,the_dbscan_eps,the_dbscan_min_samples,the_optics_min_samples,tournamet_size_parameter,t_cr_rate,t_mr_rate,t_n_points):
    
    best_cl_algorithm = ""
    best_profit = 0
    best_generation = 0
    
    

    print("Genetic Algorithm Running.....\n")
    t = get_random_population(the_policy,the_T,the_size,the_dbscan_eps,the_dbscan_min_samples,the_optics_min_samples) # init dicision vectors
    population,population_size = proccesing_population(t)
    for i in range(generations):
        print("Generation:",i)
        prospective_parents = tournament_selection(population,population_size,tournamet_size_parameter,the_dbscan_eps,the_dbscan_min_samples,the_optics_min_samples)
        print(" Selection Completed!!")
        crossover_pairs,non_crossover_pairs = crossover_decision(prospective_parents,t_cr_rate)
        children = crossover_master(crossover_pairs,prospective_parents,t_n_points)
        print(" Crossover Completed!!")   
        lst_with_mutated_children,mutated_non_s_people= mutation(children,non_crossover_pairs,t_mr_rate)
        print(" Mutation  Completed!!")
        population,best_person = new_population(population,mutated_non_s_people,lst_with_mutated_children,population_size,the_dbscan_eps,the_dbscan_min_samples,the_optics_min_samples)
        print("\n")

        if(best_person[2]>best_profit):
            best_cl_algorithm = best_person[0]
            best_profit = best_person[2]
            best_generation = i
        
        population,population_size = proccesing_population(population)
    
    with open("genetic_algorithm_results_PA_100p_new_vi.txt", "a") as file:
        file.write("\nRun with parameters: generations={}, the_policy={}, the_T={}, the_size={}, tournamet_size_parameter={}, t_cr_rate={}, t_mr_rate={}, t_n_points={}\n".format(
            generations, the_policy, the_T, the_size,tournamet_size_parameter, t_cr_rate, t_mr_rate, t_n_points))
        file.write("Best Clustering Algorithm: {}\n".format(best_cl_algorithm))
        file.write("Best Profit: {}\n".format(best_profit))
        file.write("Last Hit: {}\n".format(best_generation))



    print("\nBest Clustering Algorithm: ",best_cl_algorithm)
    print("Best Profit: ",best_profit)
    print("Last Hit: ",best_generation)

#genetic_algorithm(50,"PA",T,100,0.025,3,4,5,0.25,0.25,5)

