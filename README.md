# 🚚 Vehicle Routing Problem using Genetic Algorithm (VRP-GA)

## 📖 Overview
This repository presents an implementation of the **Vehicle Routing Problem (VRP)** with **capacity constraints**, solved using a **Genetic Algorithm (GA)**.  
The VRP is a well-known NP-hard problem in logistics and supply chain optimization, where the challenge lies in determining the optimal set of delivery routes for multiple vehicles to serve a group of customers. The key objective is to **minimize total travel distance while satisfying vehicle capacity limits and ensuring all customer demands are met**.

This project leverages **evolutionary computation techniques** to approximate near-optimal solutions, offering a practical and scalable approach compared to traditional exact methods. Additionally, it benchmarks the GA against a **Greedy heuristic baseline**, provides **performance metrics**, and includes **scalability experiments** for larger customer datasets.

---

## ⚡ Features
- ✅ **Custom Genetic Algorithm Design**  
  - Implemented with **Tournament Selection**, **Ordered Crossover**, and **Swap Mutation**.  
  - Fitness function balances **total distance minimization** with **capacity violation penalties**.  

- ✅ **Greedy Heuristic Baseline**  
  - Provides a simple nearest-customer-first approach for direct comparison.  

- ✅ **Performance Metrics & Results**  
  - Tracks runtime, vehicle utilization, and load served.  
  - Saves results in **CSV** and **Excel** formats for easy analysis.  

- ✅ **Scalability Testing**  
  - Evaluates algorithm behavior on datasets with **20, 50, and 100 customers**.  
  - Demonstrates adaptability to growing problem sizes.  

- ✅ **Visualization**  
  - **Fitness Convergence Curves** across generations.  
  - **Optimized Vehicle Routes** plotted on a 2D map.  

---

## 📊 Sample Results

### 1. Fitness Curve
The GA consistently converges to better solutions compared to the greedy heuristic:  

![Fitness Curve](results/fitness_curve.png)

### 2. Optimized Routes
Example of vehicle routes optimized by the GA:  

![Optimized Routes](results/optimized_routes.png)

---

## 🛠 Tech Stack
- **Python 3.9+**
- `numpy`
- `pandas`
- `matplotlib`
- `random`

---

## 🚀 Future Improvements
- 🔹 Extend to **VRP with Time Windows (VRPTW)**  
- 🔹 Explore **hybrid metaheuristics** (GA + Simulated Annealing / Tabu Search)  
- 🔹 Apply to **large-scale datasets (1000+ customers)**  
- 🔹 Integrate with **real-world logistics APIs** for dynamic routing  

---

## 🎯 Conclusion
The results of this project highlight the **effectiveness of Genetic Algorithms in solving combinatorial optimization problems** such as the VRP. By simulating natural evolution, the GA is able to explore a vast solution space and iteratively refine routes to reduce total travel distance while respecting vehicle capacity constraints.

Compared to the greedy heuristic, the GA produces **shorter total routes, fairer vehicle utilization, and stronger adaptability** to changing problem scales. Its ability to escape local minima makes it a **robust alternative to traditional heuristics**, which often converge prematurely to suboptimal solutions.

The **scalability experiments** reinforce its robustness, demonstrating that the GA maintains strong performance as the number of customers increases. Furthermore, the visualization of fitness curves and optimized routes provides clear evidence of convergence and real-world applicability.

From a broader perspective, this project reflects how **evolutionary computation bridges theory with industry needs**. Logistics companies, e-commerce platforms, and ride-sharing services can benefit from such algorithms to optimize **last-mile delivery, fleet management, and supply chain efficiency**.  

In essence, this project showcases how **Genetic Algorithms can deliver near-optimal, scalable, and practical solutions** to one of the most challenging logistics problems, while laying a solid foundation for future enhancements like time-window constraints and hybrid optimization strategies.  

---
