import numpy as np
import requests
import math
import random
import matplotlib.pyplot as plt


def load_data(url):
    response = requests.get(url)
    data = response.text.split()
    n = int(data[0])  # First value is n (100)
   
    matrix = np.array(data[1:], dtype=int).reshape((n, n))
    return n, matrix


url = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/assign100.txt"
n, cost_matrix = load_data(url)


# INITIAL SOLUTION (GREEDY METHOD)
def get_greedy_solution(matrix, n):
    sol = [-1] * n
    used_agents = set()
    for task in range(n):
       
        agents_by_cost = np.argsort(matrix[task])
        for agent in agents_by_cost:
            if agent not in used_agents:
                sol[task] = agent
                used_agents.add(agent)
                break
    return sol


def calculate_total_cost(sol, matrix):
    return sum(matrix[i][sol[i]] for i in range(len(sol)))


# NEIGHBOURHOOD OPERATOR (SWAP)
def swap_operator(sol):
    new_sol = list(sol)
    i, j = random.sample(range(len(sol)), 2)
    new_sol[i], new_sol[j] = new_sol[j], new_sol[i]
    return new_sol


# SIMULATED ANNEALING CORE
def simulated_annealing(matrix, n):
    # Initial Solution
    current_sol = get_greedy_solution(matrix, n)
    current_cost = calculate_total_cost(current_sol, matrix)
    best_sol = list(current_sol)
    best_cost = current_cost
   
    # Track results for reporting
    initial_cost = current_cost
    history = []
   
    # Parameters
    t = 1000
    alpha = 0.99
    t_min = 0.01
   
    while t > t_min:
        for _ in range(100):
            # Generate neighbor via SWAP
            neighbor = swap_operator(current_sol)
            n_cost = calculate_total_cost(neighbor, matrix)
           
            # Acceptance Criteria
            delta = n_cost - current_cost
            if delta < 0 or random.random() < math.exp(-delta / t):
                current_sol = neighbor
                current_cost = n_cost
               
                if current_cost < best_cost:
                    best_sol = list(current_sol)
                    best_cost = current_cost
       
        history.append(best_cost)
        t *= alpha  # Cooling
       
    return initial_cost, best_sol, best_cost, history


# EXECUTION
init_cost, final_sol, final_cost, history = simulated_annealing(cost_matrix, n)


# RESULTS & VISUALIZATION
print(f"Initial (Greedy) Cost: {init_cost}")
print(f"Best (SA) Cost: {final_cost}")
print(f"Total Improvement: {init_cost - final_cost}")


# Convergence Graph
plt.figure(figsize=(10, 5))
plt.plot(history, color='blue', linewidth=2)
plt.title("Convergence of Simulated Annealing (assign100)")
plt.xlabel("Temperature Step")
plt.ylabel("Objective Function Value (Cost)")
plt.grid(True)
plt.show()


# Assignment Heatmap (First 20x20 for visual clarity)
plt.figure(figsize=(8, 6))
plt.imshow(cost_matrix[:20, :20], cmap='YlOrRd')
plt.title("Cost Matrix Heatmap (Sub-section)")
plt.colorbar(label='Cost')
plt.show()
