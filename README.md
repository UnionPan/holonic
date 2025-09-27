# Holonic Equilibrium Simulation

This project explores the concept of "holonic equilibrium" through simulations of two different models: a continuous linear-quadratic game and a binary voting system.

## Holonic Systems

A holonic system is composed of "holons," which are autonomous entities that are simultaneously independent wholes and integrated parts of a larger system. This project models the decision-making processes within these systems.

## Models

### 1. Continuous Model (`holonic_continuous.py`)

This model implements a continuous linear-quadratic game for a holonic system. Key features include:

*   **Analytical Bayesian Holonic Equilibrium (BHE):** The script can calculate the theoretical BHE, providing a ground truth for validation.
*   **Two-Time Scale Learning:** A learning algorithm is used to find the BHE.
*   **Visualization:** The script can plot the convergence of beliefs and strategy parameters.



### 2. Binary Voting Model (`holonic_voting_simulation.py`)

This model simulates a binary voting system within holons (committees). Key features include:

*   **Interdependent Success Thresholds:** The success of one holon can affect the success threshold of others.
*   **Fixed-Point Equilibrium Analysis:** The script can solve for the theoretical fixed-point of the system's success probability.
*   **Phase Diagrams:** The `HolonicVotingVisualizer` class can generate phase diagrams to show different behavioral regimes.



