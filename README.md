# AI Engineering 

A collection of six self-contained artificial intelligence and machine learning projects covering intelligent agents, classical search and graph theory, constraint satisfaction, probabilistic reasoning, and supervised learning.

## Projects

| Project | Domain | Key Concepts & Algorithms |
| :--- | :--- | :--- |
| [autonomous-cleaning-agent](./autonomous-cleaning-agent) | Intelligent Agents | Simple reflex agent, resource/battery-constrained agent, stochastic noisy-sensor simulation, robust decision-making |
| [graph-search-and-pathfinding](./graph-search-and-pathfinding) | Search & Graph Theory | BFS, DFS, Uniform-Cost Search, Greedy Best-First, A* Search, NetworkX visualization, connectivity, cycle detection, Hierholzer's Eulerian circuit, Hamiltonian circuit |
| [csp-exam-scheduler](./csp-exam-scheduler) | Constraint Satisfaction | CSP modeling (variables, domains, conflict constraints), consistency checking, recursive backtracking search, solution validation |
| [probabilistic-reasoning-toolkit](./probabilistic-reasoning-toolkit) | Reasoning Under Uncertainty | Conditional probability estimation, Naive Bayes classifier with optional Laplace smoothing, Markov Chain multi-step forecasting & Monte Carlo simulation |
| [supervised-learning-iris-housing](./supervised-learning-iris-housing) | Supervised Machine Learning | k-NN classification, baseline comparison, confusion matrix, hyperparameter sweep (bias-variance), Simple Linear Regression (scikit-learn & closed-form OLS), RMSE/R² & residual analysis |
| [vision-and-language-classification](./vision-and-language-classification) | Computer Vision & NLP | CNN, held-out image classification, Naive Bayes, TF-IDF character n-grams, pretrained language identification |

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Any Project

Each project has its own `main.py` entry point and `README.md`:

```bash
python autonomous-cleaning-agent/main.py
python graph-search-and-pathfinding/main.py
python csp-exam-scheduler/main.py
python probabilistic-reasoning-toolkit/main.py
python supervised-learning-iris-housing/main.py
```

The vision and language project has additional dependencies and data setup described in its [project guide](./vision-and-language-classification).

### 3. Run the Full Test Suite

```bash
python -m unittest discover -s . -p "test_*.py" -v
```
