# Research Methodology

## 1. Problem Definition

RouteBench studies the single-vehicle route sequencing problem
on a real-world road network.

Given a depot and a set of delivery locations, the objective
is to find a route that starts at the depot, visits every
delivery location exactly once, and returns to the depot.

The initial model assumes:
- One vehicle.
- One depot.
- A fixed set of delivery locations.
- No time windows.
- No vehicle capacity constraints.
- No live traffic information.

## 2. Road Network Model

Represent the road network as a weighted directed graph:

G = (V, E)

Where:
- V represents road-network nodes.
- E represents directed road segments.
- w(u,v) represents the travel cost of an edge.

The initial edge cost is road distance in metres.

For two locations a and b, define:

D(a,b) = shortest-path distance from a to b in G.

The distance matrix is constructed using shortest-path
calculations on the same road graph for every algorithm.

## 3. Route Representation

Let d denote the depot and let s1, s2, ..., sn denote
the delivery locations.

A valid route is:

R = (d, s1, s2, ..., sn, d)

Its total distance is:

L(R) = D(d,s1) + sum(D(si,s(i+1))) + D(sn,d)

The objective is to minimize L(R).

## 4. Algorithms

### 4.1 Nearest Neighbour

Starting from the depot, repeatedly select the nearest
unvisited delivery location. Return to the depot after
visiting all locations.

This provides a simple greedy baseline.

### 4.2 Nearest Neighbour + 2-opt

First construct a route using Nearest Neighbour.

Then repeatedly examine pairs of route edges and reverse
the intermediate route segment when the resulting route
has a lower total cost.

Stop when no improving 2-opt move remains or the configured
iteration limit is reached.

### 4.3 Google OR-Tools

Use the OR-Tools routing solver with the same distance matrix.

Configure the solver to optimize total route distance.
Record its search parameters and time limit.

## 5. Evaluation Metrics

For each algorithm and scenario, record:

- Total route distance.
- Execution time.
- Improvement over the Nearest Neighbour baseline.
- Number of locations visited.
- Solver termination status, where applicable.

Use identical scenarios and cost matrices when comparing
algorithms.

## 6. Experimental Variables

Vary the number of delivery locations and the generated
scenario seed.

Record the configuration and random seed for each run.

## 7. Reproducibility

Each experiment should record:

- Scenario identifier.
- Random seed.
- Number of delivery locations.
- Algorithm and configuration.
- Road-network data version.
- Software and solver versions.
- Route distance and execution time.

## 8. Scope and Limitations

This is an experimental route-optimization benchmark,
not a production delivery management system.

Delivery locations are simulated. Road distances are
calculated from OpenStreetMap data. The initial model
does not represent live traffic, delivery time windows,
vehicle capacity or multiple vehicles.
