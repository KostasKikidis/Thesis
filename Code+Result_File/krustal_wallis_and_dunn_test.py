import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import kruskal
import scikit_posthocs as sp
import numpy as np
from stats import *




profits_list = [algorithm_data[sheet]['profits'] for sheet in sheets_to_analyze]


best_profits = [max(algorithm_data[sheet]['profits']) for sheet in sheets_to_analyze]


stat, p_value = kruskal(*profits_list)

if p_value < 0.05:
    print("Βρέθηκαν σημαντικές διαφορές μεταξύ των αλγορίθμων. Εκτέλεση του τεστ Dunn.\n") 

    
    dunn_results = sp.posthoc_dunn(profits_list, p_adjust='bonferroni')  
    
    print("Dunn Test Results:")
    print(dunn_results)
    print("\n")
    
    
    combinations = []
    p_vals = []
    best_profit_vals = []

    
    for i in range(len(dunn_results)):
        for j in range(i + 1, len(dunn_results)):
            algorithm1 = sheets_to_analyze[i]
            algorithm2 = sheets_to_analyze[j]
            p_val = dunn_results.iloc[i, j]
            combinations.append(f"{algorithm1} vs {algorithm2}")
            p_vals.append(p_val)
            best_profit_vals.append(f"{best_profits[i]} vs {best_profits[j]}")
            
            
            print(f"Συνδυασμός: {algorithm1} vs {algorithm2}, P-value: {p_val:.4f}, Best Profits: {best_profits[i]} vs {best_profits[j]}")
    
    print("\n")
    
    comparison_df = pd.DataFrame({
            'Comparison': combinations, 
            'P-value': p_vals, 
            'Best Profits': best_profit_vals})
    
    
    
    comparison_df = comparison_df.sort_values('P-value')

    
    plt.figure(figsize=(12, 8))

    
    colors = np.where(comparison_df['P-value'] < 0.05, 'red', 'dodgerblue')

    
    bars = plt.barh(comparison_df['Comparison'], comparison_df['P-value'], color=colors)

    
    for bar, p_val in zip(bars, comparison_df['P-value']):
        plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, 
                 f'{p_val:.3f}', va='center', ha='left', fontsize=10, color='black')

    
    plt.axvline(x=0.05, color='green', linestyle='--', label='Significance threshold (0.05)', lw=2)

    
    plt.xlabel('P-value', fontsize=12)
    plt.ylabel('Comparison of Algorithms', fontsize=12)
    plt.title('P-values from Dunn Test for Algorithm Comparisons', fontsize=14)

    
    plt.legend()

    
    plt.tight_layout()

    
    plt.show()

else:
    print("Δεν βρέθηκαν σημαντικές διαφορές μεταξύ των αλγορίθμων.")

print("=========================================================================================\n")
