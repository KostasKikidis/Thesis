
from stats import *
from scipy.stats import mannwhitneyu


results = {sheet: {'wins': 0, 'losses': 0, 'ties': 0} for sheet in sheets_to_analyze}


p_values = {sheet: {} for sheet in sheets_to_analyze}


for i, alg1 in enumerate(sheets_to_analyze):
    for j, alg2 in enumerate(sheets_to_analyze):
        if i < j:  
            profits1 = algorithm_data[alg1]['profits']
            profits2 = algorithm_data[alg2]['profits']
            
           
            stat, p_value_profits = mannwhitneyu(profits1, profits2)
            
            
            p_values[alg1][alg2] = {'profits_p_value': p_value_profits}
            
            if p_value_profits < 0.05:  
                if profits1.median() > profits2.median():
                    results[alg1]['wins'] += 1
                    results[alg2]['losses'] += 1
                else:
                    results[alg2]['wins'] += 1
                    results[alg1]['losses'] += 1
            else:
                
                resources1 = algorithm_data[alg1]['resources']
                resources2 = algorithm_data[alg2]['resources']
                
                stat, p_value_resources = mannwhitneyu(resources1, resources2)
                
                
                p_values[alg1][alg2]['resources_p_value'] = p_value_resources
                
                if p_value_resources < 0.05:  
                    if resources1.median() < resources2.median():
                        results[alg1]['wins'] += 1
                        results[alg2]['losses'] += 1
                    else:
                        results[alg2]['wins'] += 1
                        results[alg1]['losses'] += 1
                else:
                    
                    results[alg1]['ties'] += 1
                    results[alg2]['ties'] += 1


print("Results of comparisons(Wilcoxon Ranksum Test):")
print(results)
print("\n")


print("\nP-values and best profits for each pairwise comparison (Wilcoxon Ranksum Test):\n")
for alg1 in p_values:
    for alg2 in p_values[alg1]:
        best_profit1 = max(algorithm_data[alg1]['profits'])
        best_profit2 = max(algorithm_data[alg2]['profits'])
        
        print(f"Comparison between {alg1} and {alg2}:")
        print(f"P-value for profits: {p_values[alg1][alg2]['profits_p_value']:.4f}")
        print(f"Best profit - {alg1}: {best_profit1}, {alg2}: {best_profit2}")
        
        if 'resources_p_value' in p_values[alg1][alg2]:
            best_resource1 = max(algorithm_data[alg1]['resources'])
            best_resource2 = max(algorithm_data[alg2]['resources'])
            print(f"P-value for resources: {p_values[alg1][alg2]['resources_p_value']:.4f}")
            print(f"Best Hits - {alg1}: {best_resource1}, {alg2}: {best_resource2}")
        
        print("\n")


import matplotlib.pyplot as plt
import numpy as np


algorithms = list(results.keys()) 
wins = [results[alg]['wins'] for alg in algorithms]  # Νίκες
losses = [results[alg]['losses'] for alg in algorithms]  # Ήττες
ties = [results[alg]['ties'] for alg in algorithms]  # Ισοπαλίες


x = np.arange(len(algorithms)) 
width = 0.6  


fig, ax = plt.subplots(figsize=(14, 8))


bars1 = ax.bar(x, wins, width, label='Wins', color='#4CAF50')
bars2 = ax.bar(x, losses, width, bottom=wins, label='Losses', color='#F44336')
bars3 = ax.bar(x, ties, width, bottom=np.array(wins) + np.array(losses), label='Ties', color='#2196F3')


for i in range(len(x)):
    ax.text(x[i], wins[i] / 2, str(wins[i]), ha='center', va='center', color='white', fontweight='bold', fontsize=18)
    ax.text(x[i], wins[i] + losses[i] / 2, str(losses[i]), ha='center', va='center', color='white', fontweight='bold', fontsize=18)
    ax.text(x[i], wins[i] + losses[i] + ties[i] / 2, str(ties[i]), ha='center', va='center', color='white', fontweight='bold', fontsize=18)


ax.set_xlabel('Algorithms', fontsize=16)
ax.set_ylabel('Numbers', fontsize=16)
ax.set_title('Algorithm Comparison Results (Wins, Losses, Ties)', fontsize=20)
ax.set_xticks(x)
ax.set_xticklabels(algorithms,fontsize=18)
ax.legend(fontsize=18)

plt.xticks(rotation=45,fontsize=18)


plt.tight_layout()


plt.show()



print("=========================================================================================\n")