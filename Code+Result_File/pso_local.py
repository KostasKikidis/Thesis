import random
from program import *
from dbscan import *
from optics import *
from spectral_clustering import *
import numpy as np

# This function returns init Particles
def get_init_particles(t_policy,t_T,t_size,dbscan_eps,dbscan_min_samples,optics_min_samples):
    particles = get_random_population(t_policy,t_T,t_size,dbscan_eps,dbscan_min_samples,optics_min_samples)
    return particles

# Τhis function initializes the swarm
def initialize_swarm(particles_lst,a):      
    swarm = []
    Vmax_lst = []
    for p in particles_lst:
        position = p
        s_p = len(p)
        velocity = [None]*s_p
        Vmax_X1 = a*((L+0.5)-0.5)
        Vmax_lst.append(Vmax_X1)
        Vmax_X2 = a*((M+0.5)-0.5)
        Vmax_lst.append(Vmax_X2)
        Vmax_X3 = a*((1.0)-0.0)
        Vmax_lst.append(Vmax_X3)
        v_x1 = random.uniform(-Vmax_X1,Vmax_X1)
        velocity[0] = v_x1
        v_x2 = random.uniform(-Vmax_X2,Vmax_X2)
        velocity[1] = v_x2
        v_x3 = random.uniform(-Vmax_X3,Vmax_X3)
        velocity[2] = v_x3
        cl_obj_value = 0
        Vmax_Qi = a*((D__max)-0.0)
        Vmax_lst.append(Vmax_Qi)
        for i in range(3,len(velocity)):
            v_qi = random.uniform(-Vmax_Qi,Vmax_Qi)
            velocity[i] = v_qi
        best_position = position.copy()
        best_score = 0
        swarm.append((position, velocity, best_position, best_score,cl_obj_value))
    return swarm,Vmax_lst




def subtract_lists(list1, list2):
    max_length = max(len(list1), len(list2))
    result = []
    
    for i in range(max_length):
        
        val1 = list1[i] if i < len(list1) else 0
        val2 = list2[i] if i < len(list2) else 0
        result.append(val1 - val2)
    
    return result





def get_local_best(i, swarm):
    
    left_index = (i - 1) % len(swarm) 
    right_index = (i + 1) % len(swarm)  

    
    neighbors = [swarm[left_index], swarm[i], swarm[right_index]]

    
    best_particle = max(neighbors, key=lambda particle: particle[3])

    
    local_best_position = best_particle[0].copy()  # Αντιγράφουμε τη θέση για ασφάλεια
    local_best_score = best_particle[3]

    return local_best_position, local_best_score



def pso_algorithm_local_best(max_iter, the_policy, the_T, the_particles_size, a, dbscan_eps, dbscan_min_samples, optics_min_samples, param_c_1, param_c_2, param_x):
    
    print("PSO (Local Best) Running.....\n")
    particles = get_init_particles(the_policy, the_T, the_particles_size, dbscan_eps, dbscan_min_samples, optics_min_samples)
    swarm, t_Vmax_lst = initialize_swarm(particles, a)

    global_best_position = swarm[0][0]   
    global_best_score = 25

    for iterations in range(max_iter):
        print("Iteration :", iterations)

        for i in range(len(swarm)):
            position = swarm[i][0]
            velocity = swarm[i][1]
            best_position = swarm[i][2]
            best_score = swarm[i][3]
            cluster_obj_value = swarm[i][4]
            score = 0

            if(round_to_nearest_integer(position[0])==1):
                #DBSCAN
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                dbscan_custom_matrix = function_custom_distance_matrix(d,position[2],rho,X)
                dbscan_labels = new_dbscan_algorithm(dbscan_custom_matrix,dbscan_eps,dbscan_min_samples)
                cluster_indices = get_samples_per_cluster_indices(dbscan_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(position)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                score = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                cluster_obj_value = clustering_objective_value(final_teams,position[2])

            elif (round_to_nearest_integer(position[0])==2):
                #OPTICS 
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                optics_custom_matrix = function_custom_distance_matrix(d,position[2],rho,X)
                optics_labels = new_optics_algorithm(optics_min_samples,optics_custom_matrix)
                cluster_indices = get_samples_per_cluster_indices(optics_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(position)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                score = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                cluster_obj_value = clustering_objective_value(final_teams,position[2])    

            elif(round_to_nearest_integer(position[0])==3):
                #SPECTRAL CLUSTERING 
                n_of_clusters = round_to_nearest_integer(position[1])
                if(n_of_clusters==0):
                    n_of_clusters=1
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                spectral_custom_matrix = function_custom_distance_matrix(d,position[2],rho,X)
                spectral_labels = new_spectral_clustering(n_of_clusters,spectral_custom_matrix)
                cluster_indices = get_samples_per_cluster_indices(spectral_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(position)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                score = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                cluster_obj_value = clustering_objective_value(final_teams,position[2])    
            

            # Update the personal best for this particle
            if score > best_score:
                best_score = score
                best_position = position.copy() 
                
            swarm[i] = (position, velocity, best_position, best_score, cluster_obj_value)

        # Neighborhood-based local best selection
        for r in range(len(swarm)):
            # Get neighborhood particles (you can use distance-based neighborhoods as well)
            local_best_position, local_best_score = get_local_best(r, swarm)

            position = swarm[r][0]
            velocity = swarm[r][1]
            best_position = swarm[r][2]
            best_score = swarm[r][3]
            

            f_1 = random.uniform(0, 1)
            f_2 = random.uniform(0, 1)

            if(len(best_position)==len(position)):
                result_1 = [a - b for a, b in zip(best_position, position)]
            else:
                result_1 = subtract_lists(best_position,position)
            result_1_final = [x * (param_c_1*f_1) for x in result_1]
            if(len(local_best_position)==len(position)):
                result_2 = [a - b for a, b in zip(local_best_position, position)]
            else:
                result_2 = subtract_lists(local_best_position,position)
            result_2_final = [x * (param_c_2*f_2) for x in result_2]

            new_velocity =[]
            
          

            for z in range(len(velocity)):
                
                sum_value = velocity[z] + result_1_final[z] + result_2_final[z]
                sum_value = param_x*sum_value
                new_velocity.append(sum_value)
            
            if(new_velocity[0]>t_Vmax_lst[0]):
                new_velocity[0] = t_Vmax_lst[0]
            
            if(new_velocity[0]<-t_Vmax_lst[0]):
                new_velocity[0] = -t_Vmax_lst[0]    
            
            if(new_velocity[1]>t_Vmax_lst[1]):
                new_velocity[1] = t_Vmax_lst[1]
            
            if(new_velocity[1]<-t_Vmax_lst[1]):
                new_velocity[1] = -t_Vmax_lst[1]
            
            if(new_velocity[2]>t_Vmax_lst[2]):
                new_velocity[2] = t_Vmax_lst[2]
            
            if(new_velocity[2]<-t_Vmax_lst[2]):
                new_velocity[2] = -t_Vmax_lst[2]    
            

            for d in range(3,len(new_velocity)):
                if(new_velocity[d]>t_Vmax_lst[3]):
                    new_velocity[d] = t_Vmax_lst[3]
            
                if(new_velocity[d]<-t_Vmax_lst[3]):
                    new_velocity[d] = -t_Vmax_lst[3]    

            new_position =[None]*len(new_velocity)
            for j in range(len(new_velocity)):
                new_position[j] = position[j]+new_velocity[j]

            if(new_position[0]>(L+0.5)):
                new_position[0] = L+0.5
            elif(new_position[0]<0.5):
                new_position[0] = 0.5
            
            if(new_position[1]>(M+0.5)):
                new_position[1] = M+0.5
            elif(new_position[1]<0.5):
                new_position[1] = 0.5
            
            if(new_position[2]>1.0):
                new_position[2] = 1.0
            elif(new_position[2]<0.0):
                new_position[2] = 0.0                
            
            for b in range(3,len(new_position)):

                if(new_position[b]>D__max):
                    new_position[b] = D__max
                elif(new_position[b]<0.0):
                    new_position[b] = 0.0


            # Evaluate clustering performance and objective function
            score = 0
            variable_for_c_obj_value_2 = 0
            if(round_to_nearest_integer(new_position[0])==1):
                #DBSCAN
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                dbscan_custom_matrix = function_custom_distance_matrix(d,new_position[2],rho,X)
                dbscan_labels = new_dbscan_algorithm(dbscan_custom_matrix,dbscan_eps,dbscan_min_samples)
                cluster_indices = get_samples_per_cluster_indices(dbscan_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[] 
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(new_position)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                score = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                variable_for_c_obj_value_2 = clustering_objective_value(final_teams,new_position[2])

            elif (round_to_nearest_integer(new_position[0])==2):
                #OPTICS 
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                optics_custom_matrix = function_custom_distance_matrix(d,new_position[2],rho,X)
                optics_labels = new_optics_algorithm(optics_min_samples,optics_custom_matrix)
                cluster_indices = get_samples_per_cluster_indices(optics_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]   
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(new_position)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                score = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                variable_for_c_obj_value_2 = clustering_objective_value(final_teams,new_position[2])

            elif(round_to_nearest_integer(new_position[0])==3):
                #SPECTRAL CLUSTERING 
                n_of_clusters = round_to_nearest_integer(new_position[1])
                if(n_of_clusters==0):
                    n_of_clusters=1
                X = lat_and_long_lst
                d = function_for_distance_square_matrix(all_stores_pairs_and_distance)
                rho = correlation_matrix[:N]
                spectral_custom_matrix = function_custom_distance_matrix(d,new_position[2],rho,X)
                spectral_labels = new_spectral_clustering(n_of_clusters,spectral_custom_matrix)
                cluster_indices = get_samples_per_cluster_indices(spectral_labels)
                cluster_indices_list = [[key, value.tolist()] for key, value in cluster_indices.items()] 
                sorted_teams = sorted(cluster_indices_list, key=lambda x: x[0])
                final_teams =[]
                for pair in sorted_teams:
                    final_teams.append(pair[1])
                R = len(final_teams)
                _quantitities = get_Quantities(new_position)
                if (flag==True):
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,N,"PA")
                else:
                    q_per_store = get_quantities_per_store(_quantitities,final_teams,mean_demand_lst,T,R,"PB")
                score = objective_function(p,c,c_t,q_per_store,mean_demand_lst,final_teams,N)
                variable_for_c_obj_value_2 = clustering_objective_value(final_teams,new_position[2])
            if(score>best_score):
                position = new_position
                best_score = score
                best_position = new_position.copy()
                cls_obj_value = variable_for_c_obj_value_2

                swarm[r] = (new_position, new_velocity, best_position, best_score,cls_obj_value)
            else:
                swarm[r] = (position,new_velocity,best_position,best_score,cluster_obj_value)    



        
        for pleiada in swarm:
            if pleiada[3] > global_best_score:
                global_best_position = pleiada[0]
                global_best_score = pleiada[3]

        if(round_to_nearest_integer(global_best_position[0])==1):
            print("Best Clustering Algorithm : DBSCAN")
            print("Best score is :",global_best_score)
            print("\n")
            
        elif(round_to_nearest_integer(global_best_position[0])==2):
            print("Best Clustering Algorithm : OPTICS")
            print("Best score is :",global_best_score)
            print("\n")
             
        elif(round_to_nearest_integer(global_best_position[0])==3):
            print("Best Clustering Algorithm : SPECTRAL CLUSTERING")
            print("Best score is :",global_best_score)
            print("\n")

    with open("pso_local_PB_150.txt", "a") as file:
        file.write("\nRun PSO Local with parameters: iterations={}, the_policy={}, the_T={}, the_particles_size={}, a={}, c_1={}, c_2={},x={}\n".format(
            max_iter, the_policy, the_T, the_particles_size,a,param_c_1,param_c_2,param_x))
        if(round_to_nearest_integer(global_best_position[0])==1):
            file.write("Best Clustering Algorithm: DBSCAN\n")
            file.write("Best Profit: {}\n".format(global_best_score))
            print("\n")
            
        elif(round_to_nearest_integer(global_best_position[0])==2):
            file.write("Best Clustering Algorithm: OPTICS\n")
            file.write("Best Profit: {}\n".format(global_best_score))
            print("\n")
             
        elif(round_to_nearest_integer(global_best_position[0])==3):
            file.write("Best Clustering Algorithm: SPECTRAL CLUSTERING\n")
            file.write("Best Profit: {}\n".format(global_best_score))
            print("\n")
    return

#pso_algorithm_local_best(50,"PB",T,150,0.5,0.025,3,4,2.05,2.05,0.729)
