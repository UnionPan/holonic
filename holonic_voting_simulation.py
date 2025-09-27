import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import binom, norm
from scipy.optimize import fsolve
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class HolonicVotingSystem:
    """
    A simulation platform for the binary voting holonic system described in the paper.
    
    This implements the case study from Section 6, including:
    - Binary voting within holons (committees) 
    - Interdependent success thresholds
    - Truth-telling vs strategic behavior
    - Fixed-point equilibrium analysis
    """
    
    def __init__(self, num_holons, holon_size, base_threshold, coupling_strength, 
                 voter_probability, costs=(1.0, 1.0, 1.0)):
        """
        Initialize the holonic voting system.
        
        Parameters:
        -----------
        num_holons : int
            Number of holons (committees) |I|
        holon_size : int  
            Number of agents per holon n
        base_threshold : int
            Base success threshold θ
        coupling_strength : int
            Inter-holon coupling parameter γ
        voter_probability : float
            Probability each voter has type 1 (wants to vote) p
        costs : tuple
            (c0, c1, c2) cost parameters
        """
        self.I = num_holons
        self.n = holon_size
        self.theta = base_threshold
        self.gamma = coupling_strength
        self.p = voter_probability
        self.c0, self.c1, self.c2 = costs
        
        # Derived parameters
        self.delta = coupling_strength * num_holons  # Total coupling δ = γ|I|
        
    def simulate_single_round(self, truth_telling=True, random_seed=None):
        """Simulate a single round of voting across all holons."""
        if random_seed is not None:
            np.random.seed(random_seed)
            
        # Generate voter types for all holons
        voter_types = np.random.binomial(1, self.p, size=(self.I, self.n))
        
        if truth_telling:
            # Truth-telling strategy: vote = type
            votes = voter_types.copy()
        else:
            # Could implement strategic voting here
            votes = voter_types.copy()  # For now, assume truth-telling
            
        # Calculate vote totals per holon
        vote_totals = np.sum(votes, axis=1)
        
        # Determine preliminary outcomes (before coupling)
        base_successes = vote_totals >= self.theta
        
        # Calculate coupling effects
        # Each holon's threshold increases by γ * (number of other failures)
        final_outcomes = np.zeros(self.I, dtype=bool)
        
        for i in range(self.I):
            # Count failures in other holons (preliminary)
            other_failures = np.sum(~base_successes) - (1 if not base_successes[i] else 0)
            effective_threshold = self.theta + self.gamma * other_failures
            final_outcomes[i] = vote_totals[i] >= effective_threshold
            
        return {
            'voter_types': voter_types,
            'votes': votes, 
            'vote_totals': vote_totals,
            'base_successes': base_successes,
            'final_outcomes': final_outcomes,
            'success_rate': np.mean(final_outcomes)
        }
    
    def monte_carlo_simulation(self, num_trials=1000):
        """Run Monte Carlo simulation to estimate success probability."""
        success_rates = []
        
        for _ in range(num_trials):
            result = self.simulate_single_round()
            success_rates.append(result['success_rate'])
            
        return {
            'mean_success_rate': np.mean(success_rates),
            'std_success_rate': np.std(success_rates),
            'success_rates': success_rates
        }
    
    def theoretical_fixed_point(self):
        """Solve the theoretical fixed-point equation for success probability."""
        
        def fixed_point_equation(q):
            """The equation q = Φ((np - θ - δ(1-q))/√(np(1-p)))"""
            if q < 0 or q > 1:
                return float('inf')
                
            numerator = self.n * self.p - self.theta - self.delta * (1 - q)
            denominator = np.sqrt(self.n * self.p * (1 - self.p))
            
            if denominator == 0:
                return q - (1 if numerator >= 0 else 0)
            
            z = numerator / denominator
            theoretical_q = norm.cdf(z)
            return q - theoretical_q
        
        try:
            # Try to find fixed point
            q_solution = fsolve(fixed_point_equation, 0.9)[0]
            if 0 <= q_solution <= 1:
                return q_solution
        except:
            pass
            
        # Fallback: use asymptotic approximation for large n
        return self.asymptotic_success_probability()
    
    def asymptotic_success_probability(self):
        """Calculate success probability using large-n asymptotic formula."""
        np_minus_theta = self.n * self.p - self.theta
        
        if np_minus_theta > self.delta:
            return 1.0
        elif np_minus_theta < 0:
            return 0.0
        else:
            return 1.0 - np_minus_theta / self.delta
    
    def incentive_compatibility_check(self, q):
        """Check if truth-telling is incentive compatible given success rate q."""
        threshold = self.c1 / (self.c1 + self.c2)
        return q >= threshold
    
    def phase_diagram_data(self, p_range=(0.1, 0.9), gamma_range=(0, 10), 
                          n_points=20):
        """Generate data for phase diagram in (p, γ) space."""
        p_vals = np.linspace(p_range[0], p_range[1], n_points)
        gamma_vals = np.linspace(gamma_range[0], gamma_range[1], n_points)
        
        results = np.zeros((len(p_vals), len(gamma_vals)))
        ic_results = np.zeros((len(p_vals), len(gamma_vals)), dtype=bool)
        
        for i, p in enumerate(p_vals):
            for j, gamma in enumerate(gamma_vals):
                # Temporarily update parameters
                old_p, old_gamma, old_delta = self.p, self.gamma, self.delta
                self.p = p
                self.gamma = gamma
                self.delta = gamma * self.I
                
                # Calculate theoretical success probability
                q = self.theoretical_fixed_point()
                results[i, j] = q
                ic_results[i, j] = self.incentive_compatibility_check(q)
                
                # Restore parameters
                self.p, self.gamma, self.delta = old_p, old_gamma, old_delta
                
        return p_vals, gamma_vals, results, ic_results

class HolonicVotingVisualizer:
    """Visualization tools for the holonic voting system."""
    
    def __init__(self, system):
        self.system = system
        
    def plot_success_vs_probability(self, p_range=(0.1, 0.9), n_points=50):
        """Plot success rate vs voter probability for different coupling strengths."""
        p_vals = np.linspace(p_range[0], p_range[1], n_points)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Different coupling strengths
        gamma_values = [0, 0.1, 0.15, 0.2]
        
        for gamma in gamma_values:
            theoretical_q = []
            simulated_q = []
            
            for p in p_vals:
                # Update system parameters
                old_p, old_gamma, old_delta = self.system.p, self.system.gamma, self.system.delta
                self.system.p = p
                self.system.gamma = gamma
                self.system.delta = gamma * self.system.I
                
                # Theoretical prediction
                q_theory = self.system.theoretical_fixed_point()
                theoretical_q.append(q_theory)
                
                # Monte Carlo simulation (fewer trials for speed)
                mc_result = self.system.monte_carlo_simulation(num_trials=100)
                simulated_q.append(mc_result['mean_success_rate'])
                
                # Restore parameters
                self.system.p, self.system.gamma, self.system.delta = old_p, old_gamma, old_delta
            
            # Plot theoretical
            ax1.plot(p_vals, theoretical_q, label=f'γ = {gamma}', linewidth=2)
            # Plot simulated
            ax2.plot(p_vals, simulated_q, 'o-', label=f'γ = {gamma}', alpha=0.7)
        
        ax1.set_xlabel('Voter Probability p')
        ax1.set_ylabel('Success Probability q')
        ax1.set_title('Theoretical Success Probability')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.set_xlabel('Voter Probability p')
        ax2.set_ylabel('Success Probability q')
        ax2.set_title('Simulated Success Probability')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_phase_diagram(self):
        """Plot phase diagram showing different regimes."""
        p_vals, gamma_vals, q_results, ic_results = self.system.phase_diagram_data()
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Success probability heatmap
        im1 = ax1.imshow(q_results, extent=[gamma_vals[0], gamma_vals[-1], 
                                           p_vals[0], p_vals[-1]], 
                        aspect='auto', origin='lower', cmap='viridis')
        ax1.set_xlabel('Coupling Strength γ')
        ax1.set_ylabel('Voter Probability p')
        ax1.set_title('Success Probability q')
        plt.colorbar(im1, ax=ax1)
        
        # Incentive compatibility regions
        im2 = ax2.imshow(ic_results.astype(int), extent=[gamma_vals[0], gamma_vals[-1], 
                                                        p_vals[0], p_vals[-1]], 
                        aspect='auto', origin='lower', cmap='RdYlBu')
        ax2.set_xlabel('Coupling Strength γ')
        ax2.set_ylabel('Voter Probability p')
        ax2.set_title('Truth-Telling Incentive Compatible (Blue=Yes)')
        plt.colorbar(im2, ax=ax2)
        
        # Combined view
        combined = q_results * ic_results  # Only show q where IC holds
        im3 = ax3.imshow(combined, extent=[gamma_vals[0], gamma_vals[-1], 
                                          p_vals[0], p_vals[-1]], 
                        aspect='auto', origin='lower', cmap='plasma')
        ax3.set_xlabel('Coupling Strength γ')
        ax3.set_ylabel('Voter Probability p') 
        ax3.set_title('Success Probability (Only IC Regions)')
        plt.colorbar(im3, ax=ax3)
        
        # Cross-sections
        mid_idx = len(gamma_vals) // 2
        ax4.plot(gamma_vals, q_results[len(p_vals)//4, :], 'b-', label=f'p = {p_vals[len(p_vals)//4]:.2f}')
        ax4.plot(gamma_vals, q_results[len(p_vals)//2, :], 'g-', label=f'p = {p_vals[len(p_vals)//2]:.2f}')
        ax4.plot(gamma_vals, q_results[3*len(p_vals)//4, :], 'r-', label=f'p = {p_vals[3*len(p_vals)//4]:.2f}')
        ax4.set_xlabel('Coupling Strength γ')
        ax4.set_ylabel('Success Probability q')
        ax4.set_title('Cross-sections at Different p Values')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_cascade_simulation(self, num_trials=50):
        """Visualize cascading failure patterns."""
        results = []
        
        for trial in range(num_trials):
            result = self.system.simulate_single_round(random_seed=trial)
            results.append({
                'trial': trial,
                'base_success_rate': np.mean(result['base_successes']),
                'final_success_rate': result['success_rate'],
                'cascade_effect': np.mean(result['base_successes']) - result['success_rate']
            })
        
        df = pd.DataFrame(results)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Scatter plot of base vs final success rates
        ax1.scatter(df['base_success_rate'], df['final_success_rate'], alpha=0.6)
        ax1.plot([0, 1], [0, 1], 'r--', alpha=0.5, label='No cascade effect')
        ax1.set_xlabel('Base Success Rate (without coupling)')
        ax1.set_ylabel('Final Success Rate (with coupling)')
        ax1.set_title('Cascade Effects in Individual Simulations')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Histogram of cascade effects
        ax2.hist(df['cascade_effect'], bins=20, alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Cascade Effect (Base - Final Success Rate)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Distribution of Cascade Effects')
        ax2.axvline(0, color='red', linestyle='--', alpha=0.7, label='No Effect')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return df

# Example usage and demonstration
if __name__ == "__main__":
    # Create a holonic voting system
    system = HolonicVotingSystem(
        num_holons=10,      # |I| = 10 committees
        holon_size=20,      # n = 20 voters per committee  
        base_threshold=8,   # θ = 8 votes needed baseline
        coupling_strength=0.25, # γ = 2 additional votes per external failure
        voter_probability=0.4, # p = 0.5 probability of wanting to vote
        costs=(1.0, 1.0, 2.0)  # c0=1, c1=1, c2=2
    )
    
    # Create visualizer
    viz = HolonicVotingVisualizer(system)
    
    print("Holonic Voting System Initialized")
    print(f"Parameters: |I|={system.I}, n={system.n}, θ={system.theta}, γ={system.gamma}, p={system.p}")
    print(f"Total coupling δ = {system.delta}")
    print(f"Theoretical q = {system.theoretical_fixed_point():.3f}")
    print(f"Asymptotic q = {system.asymptotic_success_probability():.3f}")
    
    # Run a single simulation
    result = system.simulate_single_round()
    print(f"Single simulation: {result['success_rate']:.3f} success rate")
    
    # Quick Monte Carlo check
    mc_result = system.monte_carlo_simulation(num_trials=100)
    print(f"Monte Carlo (100 trials): {mc_result['mean_success_rate']:.3f} ± {mc_result['std_success_rate']:.3f}")
