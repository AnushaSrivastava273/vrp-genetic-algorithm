"""
Project Title: Vehicle Routing Problem using Genetic Algorithm

Description:
The Vehicle Routing Problem (VRP) is a classic combinatorial optimization problem where a fleet of vehicles must deliver goods to a set of customers from a central depot, minimizing the total distance traveled while respecting vehicle capacity constraints. VRP has real-world applications in logistics, supply chain management, and delivery services, where efficient routing saves time and costs.

Genetic Algorithms (GA) are suitable for VRP due to their ability to efficiently search large, complex solution spaces and escape local optima through evolutionary operators like crossover and mutation.
"""

import numpy as np
import matplotlib.pyplot as plt
import random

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

# ---------------------- Genetic Algorithm Components ----------------------
# Chromosome: list of customer indices (1..N), split into routes for each vehicle

def create_chromosome():
    customers = list(range(1, NUM_CUSTOMERS + 1))
    random.shuffle(customers)
    # Split into roughly equal parts for each vehicle
    split_points = np.linspace(0, NUM_CUSTOMERS, NUM_VEHICLES + 1, dtype=int)
    return [customers[split_points[i]:split_points[i+1]] for i in range(NUM_VEHICLES)]


def flatten_routes(routes):
    """Flatten routes to a single list with 0s as depot separators."""
    flat = []
    for route in routes:
        flat += [0] + route
    flat.append(0)
    return flat


def decode_chromosome(flat):
    """Convert flat chromosome to list of routes (excluding depot at start/end)."""
    routes = []
    route = []
    for gene in flat[1:]:
        if gene == 0:
            if route:
                routes.append(route)
                route = []
        else:
            route.append(gene)
    return routes


def fitness(chromosome):
    total_distance = 0
    penalty = 0
    for route in chromosome:
        load = sum(demands[c] for c in route)
        if load > VEHICLE_CAPACITY:
            penalty += 1000 * (load - VEHICLE_CAPACITY)
        prev = 0  # start at depot
        for c in route:
            total_distance += dist_matrix[prev, c]
            prev = c
        total_distance += dist_matrix[prev, 0]  # return to depot
    return total_distance + penalty


def tournament_selection(pop, k=3):
    selected = random.sample(pop, k)
    selected.sort(key=lambda x: fitness(x))
    return selected[0]


def ordered_crossover(parent1, parent2):
    # Flatten parents
    p1 = [c for route in parent1 for c in route]
    p2 = [c for route in parent2 for c in route]
    size = len(p1)
    a, b = sorted(random.sample(range(size), 2))
    child_p1 = p1[a:b]
    child = [None]*size
    child[a:b] = child_p1
    fill = [c for c in p2 if c not in child_p1]
    idx = 0
    for i in range(size):
        if child[i] is None:
            child[i] = fill[idx]
            idx += 1
    # Split child into routes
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

# Initialize population
population = [create_chromosome() for _ in range(POP_SIZE)]
best_fitness_history = []
best_solution = None
best_fitness_val = float('inf')

for gen in range(GENERATIONS):
    # Evaluate fitness
    population.sort(key=lambda x: fitness(x))
    if fitness(population[0]) < best_fitness_val:
        best_fitness_val = fitness(population[0])
        best_solution = [route[:] for route in population[0]]
    best_fitness_history.append(fitness(population[0]))
    # Elitism
    new_pop = population[:ELITE_SIZE]
    # Generate rest of new population
    while len(new_pop) < POP_SIZE:
        parent1 = tournament_selection(population)
        parent2 = tournament_selection(population)
        child = ordered_crossover(parent1, parent2)
        child = swap_mutation(child)
        new_pop.append(child)
    population = new_pop

# ---------------------- Results & Visualization ----------------------
# Plot fitness curve
plt.figure(figsize=(8,4))
plt.plot(best_fitness_history, label='Best Fitness')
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

# Print final summary
print("\nFinal Solution Summary:")
for v, route in enumerate(best_solution):
    load = sum(demands[c] for c in route)
    dist = 0
    prev = 0
    for c in route:
        dist += dist_matrix[prev, c]
        prev = c
    dist += dist_matrix[prev, 0]
    print(f"Vehicle {v+1}: Customers {route}, Load {load}/{VEHICLE_CAPACITY}, Distance {dist:.2f}")

"""
Conclusion:
Genetic Algorithm efficiently finds near-optimal solutions for VRP by exploring diverse solutions and combining good traits. Extensions can include time window constraints, hybrid GAs, or scaling to larger datasets for more realistic scenarios.
"""
