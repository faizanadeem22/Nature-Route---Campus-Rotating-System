"""
NatureRoute - Campus Routing System
Compares Brute Force, Held-Karp (DP), Greedy Nearest Neighbor and a Genetic Algorithm
on the Travelling Salesman Problem for a university campus.

Run:  python NatureRoute_Complete_Code.py      (or paste into one Google Colab cell)
Needs: numpy, pandas, matplotlib
"""

try:
    from IPython.display import display      # Colab / Jupyter
except ImportError:                          # plain Python: print tables instead
    def display(obj):
        print(obj)


# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import itertools      # for generating all permutations (Brute Force)
import random          # for the Genetic Algorithm
import time            # to measure running time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

random.seed(42)        # fixed seed so results are the same every time
np.random.seed(42)

print("Libraries loaded successfully.")

# ----------------------------------------------------------------------
# Campus map (distance matrix)
# ----------------------------------------------------------------------
locations = [
    "Main Gate",       # 0  (start and end point)
    "Library",         # 1
    "Computer Lab",    # 2
    "Admin Block",     # 3
    "Hostel",          # 4
    "Cafeteria",       # 5
    "Sports Ground",   # 6
    "Mosque",          # 7
]
n = len(locations)

# Distances in km between pairs of locations: (from, to): distance
edges = {
    (0, 1): 1.2, (0, 2): 2.0, (0, 3): 1.5, (0, 4): 3.1, (0, 5): 1.8, (0, 6): 2.7, (0, 7): 1.0,
    (1, 2): 0.8, (1, 3): 1.1, (1, 4): 2.4, (1, 5): 1.3, (1, 6): 2.2, (1, 7): 1.6,
    (2, 3): 1.4, (2, 4): 2.9, (2, 5): 0.9, (2, 6): 1.9, (2, 7): 2.5,
    (3, 4): 1.7, (3, 5): 2.1, (3, 6): 2.6, (3, 7): 0.7,
    (4, 5): 1.5, (4, 6): 1.0, (4, 7): 2.2,
    (5, 6): 1.1, (5, 7): 2.4,
    (6, 7): 2.8,
}

# Build the symmetric distance matrix
dist = [[0.0] * n for _ in range(n)]
for (i, j), d in edges.items():
    dist[i][j] = d
    dist[j][i] = d

dist_df = pd.DataFrame(dist, index=locations, columns=locations)
print("Campus Distance Matrix (km):")
display(dist_df)

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def tour_length(tour, dist):
    # Total length of a round trip: visit cities in order, then return to the first one.
    total = 0.0
    for i in range(len(tour)):
        total += dist[tour[i]][tour[(i + 1) % len(tour)]]
    return round(total, 2)


def route_text(tour):
    # Convert [0, 1, 2] into 'Main Gate → Library → Computer Lab → Main Gate'
    names = [locations[i] for i in tour] + [locations[tour[0]]]
    return " → ".join(names)


def timed(func, *args, **kwargs):
    # Run a function and also return how many seconds it took.
    start = time.perf_counter()
    result = func(*args, **kwargs)
    return result, time.perf_counter() - start


print("Example (just the order of the location numbers):")
example = list(range(n))
print(route_text(example), "=", tour_length(example, dist), "km")

# ----------------------------------------------------------------------
# Algorithm 1: Brute Force
# ----------------------------------------------------------------------
def brute_force(dist):
    n = len(dist)
    best_dist = float("inf")
    best_tour = None
    routes_checked = 0

    for perm in itertools.permutations(range(1, n)):   # city 0 is always the start
        tour = [0] + list(perm)
        d = tour_length(tour, dist)
        routes_checked += 1
        if d < best_dist:
            best_dist = d
            best_tour = tour

    return best_tour, best_dist, routes_checked


(bf_tour, bf_dist, bf_count), bf_time = timed(brute_force, dist)
print("Brute Force")
print("Routes checked :", bf_count)
print("Best route     :", route_text(bf_tour))
print("Distance       :", bf_dist, "km")
print("Time           :", round(bf_time * 1000, 2), "ms")

# ----------------------------------------------------------------------
# Algorithm 2: Held-Karp (Dynamic Programming)
# ----------------------------------------------------------------------
def held_karp(dist):
    n = len(dist)
    INF = float("inf")
    size = 1 << n                                   # 2^n subsets

    dp = [[INF] * n for _ in range(size)]
    parent = [[-1] * n for _ in range(size)]        # to rebuild the route later
    dp[1][0] = 0.0                                  # only city 0 visited, we are at city 0

    for mask in range(size):
        if not (mask & 1):                          # every valid subset must contain city 0
            continue
        for last in range(n):
            if not (mask & (1 << last)) or dp[mask][last] == INF:
                continue
            for nxt in range(n):
                if mask & (1 << nxt):               # already visited
                    continue
                new_mask = mask | (1 << nxt)
                cost = dp[mask][last] + dist[last][nxt]
                if cost < dp[new_mask][nxt]:
                    dp[new_mask][nxt] = cost
                    parent[new_mask][nxt] = last

    # Close the loop: come back to city 0
    full = size - 1
    best_dist, last = INF, -1
    for j in range(1, n):
        cost = dp[full][j] + dist[j][0]
        if cost < best_dist:
            best_dist, last = cost, j

    # Rebuild the route by walking backwards through 'parent'
    tour, mask = [], full
    while last != -1:
        tour.append(last)
        prev = parent[mask][last]
        mask ^= (1 << last)
        last = prev
    tour.reverse()

    return tour, round(best_dist, 2)


(hk_tour, hk_dist), hk_time = timed(held_karp, dist)
print("Held-Karp (Dynamic Programming)")
print("Best route :", route_text(hk_tour))
print("Distance   :", hk_dist, "km")
print("Time       :", round(hk_time * 1000, 2), "ms")

# ----------------------------------------------------------------------
# Algorithm 3: Greedy Nearest Neighbor
# ----------------------------------------------------------------------
def greedy_nearest_neighbor(dist, start=0):
    n = len(dist)
    unvisited = set(range(n))
    unvisited.remove(start)
    tour = [start]
    current = start

    while unvisited:
        nearest = min(unvisited, key=lambda city: dist[current][city])
        tour.append(nearest)
        unvisited.remove(nearest)
        current = nearest

    return tour, tour_length(tour, dist)


(gr_tour, gr_dist), gr_time = timed(greedy_nearest_neighbor, dist)
print("Greedy Nearest Neighbor")
print("Best route :", route_text(gr_tour))
print("Distance   :", gr_dist, "km")
print("Time       :", round(gr_time * 1000, 3), "ms")

# ----------------------------------------------------------------------
# Algorithm 4: Genetic Algorithm
# ----------------------------------------------------------------------
def genetic_algorithm(dist, pop_size=100, generations=200, mutation_rate=0.2,
                      elite_size=2, tournament_size=5, seed=42):
    rng = random.Random(seed)
    n = len(dist)

    def random_tour():
        middle = list(range(1, n))
        rng.shuffle(middle)
        return [0] + middle                       # city 0 is always first

    def tournament_select(population, fitness):
        # pick a few random routes and return the best of them
        contenders = rng.sample(range(len(population)), min(tournament_size, len(population)))
        winner = min(contenders, key=lambda i: fitness[i])
        return population[winner]

    def order_crossover(p1, p2):
        # copy a slice from parent 1, fill the remaining positions in the order of parent 2
        a, b = sorted(rng.sample(range(1, n), 2))
        child = [None] * n
        child[0] = 0
        child[a:b + 1] = p1[a:b + 1]
        used = set(child[a:b + 1])
        fill = [c for c in p2[1:] if c not in used]
        k = 0
        for i in range(1, n):
            if child[i] is None:
                child[i] = fill[k]
                k += 1
        return child

    def mutate(tour):
        if rng.random() < mutation_rate:
            i, j = rng.sample(range(1, n), 2)
            tour[i], tour[j] = tour[j], tour[i]   # swap mutation
        return tour

    # 1. Create the first generation randomly
    population = [random_tour() for _ in range(pop_size)]
    best_tour, best_dist = None, float("inf")
    history = []                                   # best distance in every generation

    for gen in range(generations):
        fitness = [tour_length(t, dist) for t in population]

        # keep track of the best route so far
        gen_best = min(range(pop_size), key=lambda i: fitness[i])
        if fitness[gen_best] < best_dist:
            best_dist = fitness[gen_best]
            best_tour = population[gen_best][:]
        history.append(best_dist)

        # 2. Build the next generation
        ranked = sorted(range(pop_size), key=lambda i: fitness[i])
        new_population = [population[i][:] for i in ranked[:elite_size]]   # elitism
        while len(new_population) < pop_size:
            parent1 = tournament_select(population, fitness)
            parent2 = tournament_select(population, fitness)
            child = order_crossover(parent1, parent2)
            new_population.append(mutate(child))
        population = new_population

    return best_tour, best_dist, history


(ga_tour, ga_dist, ga_history), ga_time = timed(genetic_algorithm, dist)
print("Genetic Algorithm")
print("Best route :", route_text(ga_tour))
print("Distance   :", ga_dist, "km")
print("Time       :", round(ga_time * 1000, 2), "ms")

# ----------------------------------------------------------------------
# Comparison table
# ----------------------------------------------------------------------
results = pd.DataFrame({
    "Algorithm": ["Brute Force", "Held-Karp (DP)", "Greedy Nearest Neighbor", "Genetic Algorithm"],
    "Distance (km)": [bf_dist, hk_dist, gr_dist, ga_dist],
    "Time (ms)": [round(bf_time * 1000, 2), round(hk_time * 1000, 2),
                  round(gr_time * 1000, 3), round(ga_time * 1000, 2)],
    "Route": [route_text(bf_tour), route_text(hk_tour), route_text(gr_tour), route_text(ga_tour)],
})

optimal = results["Distance (km)"].min()
results["Gap from best (%)"] = ((results["Distance (km)"] - optimal) / optimal * 100).round(2)

print("=" * 60)
print("            NatureRoute – Algorithm Comparison")
print("=" * 60)
display(results[["Algorithm", "Distance (km)", "Time (ms)", "Gap from best (%)"]])

best_row = results.loc[results["Distance (km)"].idxmin()]
print("\nBEST ROUTE FOUND")
print(best_row["Route"])
print("Total distance:", best_row["Distance (km)"], "km")
print("(Found by:", ", ".join(results.loc[results["Distance (km)"] == optimal, "Algorithm"]) + ")")

# ----------------------------------------------------------------------
# Graphs: distance and time
# ----------------------------------------------------------------------
colors = ["#4c78a8", "#59a14f", "#f28e2b", "#b07aa1"]
names = results["Algorithm"].tolist()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# Distance comparison
bars = axes[0].bar(names, results["Distance (km)"], color=colors)
axes[0].set_title("Total Distance by Algorithm")
axes[0].set_ylabel("Distance (km)")
axes[0].tick_params(axis="x", rotation=20)
for bar, v in zip(bars, results["Distance (km)"]):
    axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.1, f"{v}", ha="center")

# Time comparison (log scale because times differ a lot)
bars = axes[1].bar(names, results["Time (ms)"], color=colors)
axes[1].set_yscale("log")
axes[1].set_title("Running Time by Algorithm (log scale)")
axes[1].set_ylabel("Time (ms)")
axes[1].tick_params(axis="x", rotation=20)
for bar, v in zip(bars, results["Time (ms)"]):
    axes[1].text(bar.get_x() + bar.get_width() / 2, v * 1.1, f"{v}", ha="center")

plt.tight_layout()
plt.show()

# ----------------------------------------------------------------------
# Graph: GA convergence
# ----------------------------------------------------------------------
# Genetic Algorithm convergence graph: best distance found in each generation
plt.figure(figsize=(8, 4.5))
plt.plot(ga_history, color="#b07aa1", linewidth=2, label="Genetic Algorithm (best so far)")
plt.axhline(optimal, color="#59a14f", linestyle="--", label=f"Optimal = {optimal} km")
plt.title("Genetic Algorithm Convergence")
plt.xlabel("Generation")
plt.ylabel("Best distance (km)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

first_opt = next((g for g, d in enumerate(ga_history) if d <= optimal), None)
print("GA first reached the best distance at generation:", first_opt)

# ----------------------------------------------------------------------
# Graph: route drawing
# ----------------------------------------------------------------------
# Draw the campus and the routes. Locations are placed on a circle just for drawing.
angles = [2 * np.pi * i / n for i in range(n)]
pos = [(np.cos(a), np.sin(a)) for a in angles]


def draw_route(ax, tour, title, color):
    for i, (x, y) in enumerate(pos):
        ax.scatter(x, y, s=500, color="#dddddd", edgecolor="black", zorder=3)
        ax.text(x * 1.22, y * 1.22, locations[i], ha="center", va="center", fontsize=9)
    full = tour + [tour[0]]
    for step in range(len(tour)):
        a, b = full[step], full[step + 1]
        ax.annotate("", xy=pos[b], xytext=pos[a],
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.8, shrinkA=14, shrinkB=14))
        ax.text(pos[a][0], pos[a][1], str(step + 1), ha="center", va="center",
                fontsize=9, fontweight="bold", zorder=4)
    ax.set_title(title)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")


fig, axes = plt.subplots(1, 2, figsize=(13, 6))
draw_route(axes[0], hk_tour, f"Optimal Route (Held-Karp): {hk_dist} km", "#59a14f")
draw_route(axes[1], gr_tour, f"Greedy Route: {gr_dist} km", "#f28e2b")
plt.tight_layout()
plt.show()

# ----------------------------------------------------------------------
# Scalability test
# ----------------------------------------------------------------------
def random_distance_matrix(size, seed):
    rng = np.random.default_rng(seed)
    m = rng.uniform(1, 10, size=(size, size))
    m = (m + m.T) / 2
    np.fill_diagonal(m, 0)
    return m.round(2).tolist()


sizes = [5, 6, 7, 8, 9, 10]
rows = []
for s in sizes:
    d = random_distance_matrix(s, seed=s)
    (_, bf_d, _), t_bf = timed(brute_force, d)
    (_, hk_d), t_hk = timed(held_karp, d)
    (_, gr_d), t_gr = timed(greedy_nearest_neighbor, d)
    (_, ga_d, _), t_ga = timed(genetic_algorithm, d)
    rows.append({
        "Locations": s,
        "BF time (s)": round(t_bf, 4), "HK time (s)": round(t_hk, 4),
        "Greedy time (s)": round(t_gr, 6), "GA time (s)": round(t_ga, 4),
        "Optimal (km)": bf_d, "Greedy (km)": gr_d, "GA (km)": ga_d,
    })

scal = pd.DataFrame(rows)
display(scal)

plt.figure(figsize=(8, 5))
plt.plot(scal["Locations"], scal["BF time (s)"], "o-", label="Brute Force")
plt.plot(scal["Locations"], scal["HK time (s)"], "s-", label="Held-Karp")
plt.plot(scal["Locations"], scal["Greedy time (s)"], "^-", label="Greedy")
plt.plot(scal["Locations"], scal["GA time (s)"], "d-", label="Genetic Algorithm")
plt.yscale("log")
plt.xlabel("Number of locations")
plt.ylabel("Time (seconds, log scale)")
plt.title("Running Time vs Number of Locations")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
