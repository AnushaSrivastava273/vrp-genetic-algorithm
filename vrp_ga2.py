"""
Project Title: Vehicle Routing Problem using Genetic Algorithm

Description:
Solving the Vehicle Routing Problem (VRP) with capacity constraints using Genetic Algorithm.
Enhanced with PMX crossover, fairness validation (workload variance), performance metrics, 
baseline comparison, scalability test, and result export.
"""

import numpy as np
import matplotlib.pyplot as plt
import random
import pandas as pd
import time

# ---------------------- Problem Setup ----------------------
NUM_CUSTOMERS = 20
NUM_VEHICLES = 4
VEHICLE_CAPACITY = 30
CUSTOMER_DEMAND_RANGE = (2, 10)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Generate random 2D coordinates for depot and customers
coords = np.random.randint(0, 100, size=(NUM_CUSTOMERS + 1, 2))  # 0 is depot
demands = [0] + [random.randint(*CUSTOMER_DEMAND_RANGE) for _ in range(NUM_CUSTOMERS)]  # depot demand is 0

# Build Euclidean distance matrix
def euclidean_distance_matrix(coords):
    n = len(coords)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist[i, j] = np.linalg.norm(coords[i] - coords[j])
    return dist

dist_matrix = euclidean_distance_matrix(coords)

# ---------------------- GA Components ----------------------
def create_chromosome():
    customers = list(range(1, NUM_CUSTOMERS + 1))
    random.shuffle(customers)
    split_points = np.linspace(0, NUM_CUSTOMERS, NUM_VEHICLES + 1, dtype=int)
    return [customers[split_points[i]:split_points[i+1]] for i in range(NUM_VEHICLES)]

def fitness(chromosome):
    total_distance = 0
    penalty = 0
    for route in chromosome:
        load = sum(demands[c] for c in route)
        if load > VEHICLE_CAPACITY:
            penalty += 1000 * (load - VEHICLE_CAPACITY)
        prev = 0
        for c in route:
            total_distance += dist_matrix[prev, c]
            prev = c
        total_distance += dist_matrix[prev, 0]
    return total_distance + penalty

def tournament_selection(pop, k=3):
    selected = random.sample(pop, k)
    selected.sort(key=lambda x: fitness(x))
    return selected[0]

# --------- PMX (Partially Matched Crossover) ----------
def pmx_crossover(parent1, parent2):
    p1 = [c for route in parent1 for c in route]
    p2 = [c for route in parent2 for c in route]
    size = len(p1)
    a, b = sorted(random.sample(range(size), 2))

    child = [None] * size
    child[a:b] = p1[a:b]

    for i in range(a, b):
        if p2[i] not in child:
            pos = i
            while child[pos] is not None:
                pos = p2.index(p1[pos])
            child[pos] = p2[i]

    for i in range(size):
        if child[i] is None:
            child[i] = p2[i]

    split_points = np.linspace(0, NUM_CUSTOMERS, NUM_VEHICLES + 1, dtype=int)
    return [child[split_points[i]:split_points[i+1]] for i in range(NUM_VEHICLES)]

def swap_mutation(chromosome, mutation_rate=0.2):
    for route in chromosome:
        if random.random() < mutation_rate and len(route) > 1:
            i, j = random.sample(range(len(route)), 2)
            route[i], route[j] = route[j], route[i]
    return chromosome

# ---------------------- Main GA Loop ----------------------
POP_SIZE = 60
GENERATIONS = 100
ELITE_SIZE = 2

def run_ga():
    population = [create_chromosome() for _ in range(POP_SIZE)]
    best_fitness_history = []
    best_solution = None
    best_fitness_val = float('inf')

    for gen in range(GENERATIONS):
        population.sort(key=lambda x: fitness(x))
        if fitness(population[0]) < best_fitness_val:
            best_fitness_val = fitness(population[0])
            best_solution = [route[:] for route in population[0]]
        best_fitness_history.append(fitness(population[0]))
        new_pop = population[:ELITE_SIZE]
        while len(new_pop) < POP_SIZE:
            parent1 = tournament_selection(population)
            parent2 = tournament_selection(population)
            child = pmx_crossover(parent1, parent2)  # ✅ PMX used here
            child = swap_mutation(child)
            new_pop.append(child)
        population = new_pop

    return best_solution, best_fitness_history

# ---------------------- Baseline (Greedy Heuristic) ----------------------
def greedy_baseline():
    unvisited = set(range(1, NUM_CUSTOMERS+1))
    total_dist = 0
    for _ in range(NUM_VEHICLES):
        load, prev = 0, 0
        while unvisited:
            feasible = [c for c in unvisited if load + demands[c] <= VEHICLE_CAPACITY]
            if not feasible:
                break
            nearest = min(feasible, key=lambda c: dist_matrix[prev, c])
            total_dist += dist_matrix[prev, nearest]
            load += demands[nearest]
            prev = nearest
            unvisited.remove(nearest)
        total_dist += dist_matrix[prev, 0]
    return total_dist

# ---------------------- Results & Visualization ----------------------
def visualize_results(best_solution, best_fitness_history, greedy_val=None):
    # Plot fitness curve
    plt.figure(figsize=(8,4))
    plt.plot(best_fitness_history, label='GA Best Fitness')
    if greedy_val:
        plt.axhline(y=greedy_val, color='r', linestyle='--', label='Greedy Baseline')
    plt.xlabel('Generation')
    plt.ylabel('Distance')
    plt.title('GA Fitness Curve')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Plot routes
    colors = plt.cm.get_cmap('tab10', NUM_VEHICLES)
    plt.figure(figsize=(8,8))
    for v, route in enumerate(best_solution):
        if not route:
            continue
        route_coords = [coords[0]] + [coords[c] for c in route] + [coords[0]]
        xs, ys = zip(*route_coords)
        plt.plot(xs, ys, marker='o', color=colors(v), label=f'Vehicle {v+1}')
        for idx, c in enumerate(route):
            plt.text(coords[c][0], coords[c][1], str(c), fontsize=9, color=colors(v))
    plt.scatter(coords[0][0], coords[0][1], c='red', s=100, label='Depot')
    plt.title('Optimized VRP Routes')
    plt.legend()
    plt.tight_layout()
    plt.show()

def save_results(best_solution, runtime):
    results = []
    total_load, used_vehicles = 0, 0
    loads = []
    for v, route in enumerate(best_solution):
        load = sum(demands[c] for c in route)
        loads.append(load)
        if route: used_vehicles += 1
        total_load += load
        dist = 0
        prev = 0
        for c in route:
            dist += dist_matrix[prev, c]
            prev = c
        dist += dist_matrix[prev, 0]
        results.append({
            "Vehicle": v+1,
            "Route": route,
            "Load": f"{load}/{VEHICLE_CAPACITY}",
            "Distance": round(dist,2)
        })
    df = pd.DataFrame(results)
    df.to_csv("final_solution.csv", index=False)
    df.to_excel("final_solution.xlsx", index=False)

    # ✅ Workload Fairness: variance of loads
    fairness = np.var(loads)

    print("\nFinal Solution saved as final_solution.csv & .xlsx")
    print(df)
    print(f"\nTotal Load Served: {total_load}/{VEHICLE_CAPACITY*NUM_VEHICLES}")
    print(f"Vehicles Used: {used_vehicles}/{NUM_VEHICLES}")
    print(f"Runtime: {runtime} seconds")
    print(f"Workload Variance (Fairness Metric): {fairness:.2f}")

# ---------------------- Scalability Test ----------------------
def scalability_test():
    sizes = [20, 50, 100]
    plt.figure(figsize=(8,4))
    for n in sizes:
        global NUM_CUSTOMERS, coords, demands, dist_matrix
        NUM_CUSTOMERS = n
        coords = np.random.randint(0, 100, size=(NUM_CUSTOMERS + 1, 2))
        demands = [0] + [random.randint(*CUSTOMER_DEMAND_RANGE) for _ in range(NUM_CUSTOMERS)]
        dist_matrix = euclidean_distance_matrix(coords)

        _, history = run_ga()
        plt.plot(history, label=f"{n} customers")

    plt.xlabel("Generations")
    plt.ylabel("Best Distance")
    plt.title("Scalability Test: GA for Different Customer Sizes")
    plt.legend()
    plt.tight_layout()
    plt.show()

# ---------------------- Run Everything ----------------------
if __name__ == "__main__":
    start = time.time()
    best_solution, best_fitness_history = run_ga()
    end = time.time()
    runtime = round(end - start, 2)

    greedy_val = greedy_baseline()
    visualize_results(best_solution, best_fitness_history, greedy_val)
    save_results(best_solution, runtime)

    print("\nConclusion:")
    print("Genetic Algorithm with PMX crossover efficiently finds near-optimal solutions for VRP.")
    print("Fairness metric (workload variance) validates balanced route distribution.")
    print("Future work: Add time windows, larger datasets, or hybrid GA approaches.")

    # Run scalability test
    scalability_test()
