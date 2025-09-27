import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

class HolonicQuadraticGame:
    """
    Implements the Continuous Linear-Quadratic Game for a holonic system.

    This class defines the game rules and parameters, and crucially, calculates
    the analytical BHE, providing a ground truth for validating the learning algorithm.
    """
    def __init__(self, num_holons, agents_per_holon, D, kappa, gamma):
        """
        Initializes the game with given parameters.
        """
        self.I = num_holons
        self.n = agents_per_holon
        self.D = D
        self.kappa = kappa
        self.gamma = gamma

        # Pre-calculate matrix A for outcome calculation
        E = np.ones((self.I, self.I))
        self.A = (1 + self.gamma) * np.eye(self.I) - self.gamma * E
        if np.linalg.det(self.A) == 0:
            raise ValueError("Matrix A is singular. Check game parameters.")
        self.A_inv = np.linalg.inv(self.A)
        
        # Assume agent types are drawn from Uniform(0, 1)
        self.E_xi = 0.5
        self.E_xi2 = 1/3.0

    def calculate_outcomes(self, agent_actions):
        """
        Calculates the continuous outcomes for all holons using the linear model.

        Args:
            agent_actions (np.array): A (I x n) matrix of all agent actions.

        Returns:
            np.array: A vector of holon outcomes omega of size I.
        """
        # Aggregate contributions are averaged
        X = np.mean(agent_actions, axis=1) # Shape: (I,)
        b = X - (self.kappa + self.gamma * (self.I - 1))
        
        outcomes = self.A_inv @ b
        return outcomes

    def calculate_theoretical_bhe(self):
        """
        Calculates the analytical BHE (q*, theta*) for the linear-quadratic game.
        """
        # Equilibrium strategy is mu*(xi) = D - xi.
        # For this to be a valid parameterization without clipping, D must be 1.
        if not np.isclose(self.D, 1.0):
             print("Warning: D is not 1. The dominant strategy may lie outside the clipped range.")
        
        theta_star = np.array([-1.0, self.D])

        # Equilibrium expected outcome q*
        numerator = (1 - self.E_xi) - self.kappa - self.gamma * (self.I - 1)
        denominator = 1 - self.gamma * (self.I - 1)
        
        if abs(denominator) < 1e-9:
            q_star = np.nan
        else:
            q_star = numerator / denominator

        return q_star, theta_star

class TwoTimeScaleLearner:
    """
    Implements the two-time scale learning algorithm to find the BHE.
    """
    def __init__(self, game, alpha_0, beta_0, num_steps):
        """
        Initializes the learner.
        """
        self.game = game
        self.alpha_0 = alpha_0 # Initial fast learning rate
        self.beta_0 = beta_0   # Initial slow learning rate
        self.T = num_steps
        
        # Initialize beliefs and strategy parameters randomly
        self.q_beliefs = np.random.rand(self.game.I)
        self.strategy_params = np.random.randn(self.game.I, self.game.n, 2) * 0.1
        
        # History for plotting
        self.q_history = []
        self.theta_history = []

    def _get_analytical_gradient(self, theta_k):
        """
        Calculates the analytical gradient of an agent's expected cost.
        """
        theta_1, theta_0 = theta_k
        
        # E[dJ/d(theta_0)] = theta_1*E[xi] + theta_0 - D + E[xi]
        grad_0 = theta_1 * self.game.E_xi + theta_0 - self.game.D + self.game.E_xi
        
        # E[dJ/d(theta_1)] = theta_1*E[xi^2] + theta_0*E[xi] - D*E[xi] + E[xi^2]
        grad_1 = theta_1 * self.game.E_xi2 + theta_0 * self.game.E_xi - self.game.D * self.game.E_xi + self.game.E_xi2
        
        return np.array([grad_1, grad_0])

    def run_simulation(self):
        """
        Runs the full two-time scale learning simulation.
        """
        for t in tqdm(range(self.T), desc="Simulating Holonic Learning"):
            alpha_t = self.alpha_0 / (t + 1)**0.6
            beta_t = self.beta_0 / (t + 1)**0.9

            new_strategy_params = np.copy(self.strategy_params)
            
            # --- Fast Timescale: Strategy Updates ---
            for i in range(self.game.I):
                for k in range(self.game.n):
                    grad = self._get_analytical_gradient(self.strategy_params[i, k])
                    new_strategy_params[i, k] -= alpha_t * grad
            
            self.strategy_params = new_strategy_params
            
            # --- Outcome Generation ---
            agent_types = np.random.rand(self.game.I, self.game.n)
            agent_actions = np.zeros_like(agent_types)
            for i in range(self.game.I):
                for k in range(self.game.n):
                    # Use clipped strategy for action generation
                    action = self.strategy_params[i,k,0] * agent_types[i,k] + self.strategy_params[i,k,1]
                    agent_actions[i,k] = np.clip(action, 0, 1)

            current_outcomes = self.game.calculate_outcomes(agent_actions)

            # --- Slow Timescale: Belief Updates ---
            self.q_beliefs = (1 - beta_t) * self.q_beliefs + beta_t * current_outcomes
            
            # --- Store History ---
            self.q_history.append(np.mean(self.q_beliefs))
            self.theta_history.append(np.mean(self.strategy_params, axis=(0,1)))

        return self.q_history, self.theta_history

    def _get_best_response_params(self):
        """
        Calculates the analytical best-response strategy parameters.
        For this specific LQ game, this corresponds to the dominant strategy.
        """
        return np.array([-1.0, self.game.D])

    def run_simulation_br(self):
        """
        Runs the simulation using direct best-response dynamics for the fast timescale.
        """
        # Reset history for a clean run
        self.q_history = []
        self.theta_history = []
        
        for t in tqdm(range(self.T), desc="Simulating Holonic BR Learning"):
            alpha_t = self.alpha_0 / (t + 1)**0.6
            beta_t = self.beta_0 / (t + 1)**0.9

            # --- Fast Timescale: Best-Response Update ---
            best_response_params = self._get_best_response_params()
            # The strategy profile smoothly updates towards the analytical best response
            self.strategy_params = (1 - alpha_t) * self.strategy_params + alpha_t * best_response_params
            
            # --- Outcome Generation ---
            agent_types = np.random.rand(self.game.I, self.game.n)
            agent_actions = np.zeros_like(agent_types)
            for i in range(self.game.I):
                for k in range(self.game.n):
                    # Use clipped strategy for action generation
                    action = self.strategy_params[i,k,0] * agent_types[i,k] + self.strategy_params[i,k,1]
                    agent_actions[i,k] = np.clip(action, 0, 1)

            current_outcomes = self.game.calculate_outcomes(agent_actions)

            # --- Slow Timescale: Belief Updates ---
            self.q_beliefs = (1 - beta_t) * self.q_beliefs + beta_t * current_outcomes
            
            # --- Store History ---
            self.q_history.append(np.mean(self.q_beliefs))
            self.theta_history.append(np.mean(self.strategy_params, axis=(0,1)))

        return self.q_history, self.theta_history


def plot_results(q_history, theta_history, theoretical_q, theoretical_theta, params):
    """Plots the simulation results."""
    sns.set_theme(style="whitegrid", context="talk")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), sharex=True)
    
    # Plot 1: Convergence of Beliefs (q)
    ax1.plot(q_history, label=r'Simulated Average Belief ($\mathbb{E}_{q_t}[\omega]$)', color='royalblue', linewidth=2.5)
    if not np.isnan(theoretical_q):
        ax1.axhline(y=theoretical_q, color='crimson', linestyle='--', linewidth=2.5, label=r'Theoretical Equilibrium ($\mathbb{E}_{q^*}[\omega]$)')
    ax1.set_ylabel(fr'Expected Holon Outcome ($\omega$)')
    ax1.set_title('Convergence to Bayesian Holonic Equilibrium', fontsize=18, pad=15)
    ax1.legend()
    ax1.grid(True, which='both', linestyle='--', linewidth=0.7)

    # Plot 2: Convergence of Strategy Parameters (theta)
    theta_history = np.array(theta_history)
    ax2.plot(theta_history[:, 0], label=r'Simulated Avg. $\theta_1$ (Responsiveness)', color='seagreen', linewidth=2.5)
    ax2.plot(theta_history[:, 1], label=r'Simulated Avg. $\theta_0$ (Baseline)', color='darkorange', linewidth=2.5)
    
    ax2.axhline(y=theoretical_theta[0], color='seagreen', linestyle='--', linewidth=2.5, label=r'Theoretical $\theta_1^* = -1.0$')
    ax2.axhline(y=theoretical_theta[1], color='darkorange', linestyle='--', linewidth=2.5, label=fr'Theoretical $\theta_0^* = D = {theoretical_theta[1]}$')

    ax2.set_xlabel('Simulation Time Step (t)')
    ax2.set_ylabel('Strategy Parameter Value')
    ax2.legend()
    ax2.grid(True, which='both', linestyle='--', linewidth=0.7)
    
    fig.suptitle(f"Holonic Learning (|I|={params['num_holons']}, n={params['agents_per_holon']}, "
                 fr"$\kappa$={params['kappa']}, $\gamma$={params['gamma']})", fontsize=20)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

if __name__ == '__main__':
    # --- Parameter Selection ---
    # Agent types are Uniform(0,1), so E[xi] = 0.5
    E_xi = 0.5
    
    # 1. Set fixed parameters
    D_PARAM = 1.0 # Must be 1 to keep actions in [0,1]
    NUM_HOLONS = 5
    AGENTS_PER_HOLON = 10
    KAPPA = 0.1 # Base threshold
    
    # 2. Constrain gamma
    gamma_max = (1 - E_xi - KAPPA) / (NUM_HOLONS - 1)
    # Choose gamma to be safely within the bound
    GAMMA = gamma_max * 0.5 
    
    PARAMS = {
        'num_holons': NUM_HOLONS,
        'agents_per_holon': AGENTS_PER_HOLON,
        'D': D_PARAM,
        'kappa': KAPPA,
        'gamma': GAMMA
    }
    
    LEARNING_PARAMS = {
        'alpha_0': 1.8,  # Initial fast learning rate
        'beta_0': 0.25,  # Initial slow learning rate
        'num_steps': 500
    }

    # 3. Set up the game and calculate theoretical BHE
    game = HolonicQuadraticGame(**PARAMS)
    q_star, theta_star = game.calculate_theoretical_bhe()
    print("--- System Parameters ---")
    for key, val in PARAMS.items(): print(f"{key}: {val:.4f}")
    print(f"\nMax allowed gamma for q* in [0,1] is: {gamma_max:.4f}")
    print("\n--- Theoretical BHE ---")
    print(f"Equilibrium Outcome (q*): {q_star:.4f}")
    print(f"Equilibrium Strategy (theta*): [{theta_star[0]:.2f}, {theta_star[1]:.2f}]")

    # 4. Set up and run the learner using the new best-response dynamic
    learner = TwoTimeScaleLearner(game=game, **LEARNING_PARAMS)
    print("\nRunning simulation with Best-Response Dynamics...")
    q_hist, theta_hist = learner.run_simulation()

    # 5. Plot the results
    plot_results(q_hist, theta_hist, q_star, theta_star, PARAMS)

