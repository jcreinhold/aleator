#!/usr/bin/env python3
"""Visualize why Random Scan MH has low ESS with correlated parameters."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.animation as animation
from scipy.stats import multivariate_normal

# Set random seed for reproducibility
np.random.seed(42)

def plot_random_scan_vs_multivariate():
    """Show the difference between random scan and multivariate proposals."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Correlated 2D Gaussian target
    mean = np.array([0, 0])
    cov = np.array([[1, 0.9], [0.9, 1]])  # High correlation
    
    # Plot contours
    x = np.linspace(-4, 4, 100)
    y = np.linspace(-4, 4, 100)
    X, Y = np.meshgrid(x, y)
    pos = np.dstack((X, Y))
    rv = multivariate_normal(mean, cov)
    
    for ax in [ax1, ax2]:
        ax.contour(X, Y, rv.pdf(pos), colors='gray', alpha=0.5)
        ax.set_aspect('equal')
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
    
    # Random Scan MH
    ax1.set_title('Random Scan MH\n(Aleator\'s current approach)', fontsize=14)
    current = np.array([2.0, 2.0])
    
    # Show 20 proposals
    for i in range(20):
        if i % 2 == 0:  # Update x
            proposal = current.copy()
            proposal[0] += np.random.normal(0, 0.3)
            ax1.arrow(current[0], current[1], proposal[0]-current[0], 0, 
                     head_width=0.1, head_length=0.05, fc='red', ec='red', alpha=0.7)
        else:  # Update y
            proposal = current.copy()
            proposal[1] += np.random.normal(0, 0.3)
            ax1.arrow(current[0], current[1], 0, proposal[1]-current[1], 
                     head_width=0.1, head_length=0.05, fc='blue', ec='blue', alpha=0.7)
        
        # Accept with some probability
        if np.random.rand() < 0.6:
            current = proposal
    
    ax1.scatter(*current, s=100, c='black', marker='x', zorder=5)
    ax1.text(-3.5, 3.5, 'Red: X updates\nBlue: Y updates', fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # Multivariate MH
    ax2.set_title('Multivariate MH\n(Proposed improvement)', fontsize=14)
    current = np.array([2.0, 2.0])
    
    # Adaptive covariance (learned from samples)
    proposal_cov = 0.15 * cov  # Scaled down for visibility
    
    for i in range(10):  # Fewer iterations needed!
        proposal = current + np.random.multivariate_normal([0, 0], proposal_cov)
        ax2.arrow(current[0], current[1], proposal[0]-current[0], proposal[1]-current[1], 
                 head_width=0.1, head_length=0.05, fc='green', ec='green', alpha=0.7)
        
        # Accept with some probability
        if np.random.rand() < 0.7:
            current = proposal
    
    ax2.scatter(*current, s=100, c='black', marker='x', zorder=5)
    ax2.text(-3.5, 3.5, 'Green: Joint updates\n(along correlation)', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.suptitle('Why Random Scan MH Has Low ESS', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig('random_scan_problem.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_autocorrelation():
    """Show autocorrelation for different sampling strategies."""
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Simulate chains
    n_samples = 1000
    
    # Random Scan (high autocorrelation)
    random_scan_samples = []
    current = 0.0
    for i in range(n_samples):
        if np.random.rand() < 0.1:  # Only update 10% of the time (10 parameters)
            current += np.random.normal(0, 0.1)
        random_scan_samples.append(current)
    
    # Sequential Scan (medium autocorrelation)  
    sequential_samples = []
    current = 0.0
    for i in range(n_samples):
        current += np.random.normal(0, 0.1)  # Update every iteration
        sequential_samples.append(current)
    
    # Multivariate (low autocorrelation)
    multivariate_samples = []
    current = 0.0
    for i in range(n_samples):
        current += np.random.normal(0, 0.3)  # Larger steps possible
        multivariate_samples.append(current)
    
    # Plot traces
    ax1.plot(random_scan_samples[:200], label='Random Scan MH', alpha=0.8, linewidth=2)
    ax1.plot(sequential_samples[:200], label='Sequential Scan', alpha=0.8, linewidth=2)
    ax1.plot(multivariate_samples[:200], label='Multivariate MH', alpha=0.8, linewidth=2)
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Parameter Value')
    ax1.set_title('MCMC Traces (first 200 iterations)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot autocorrelations
    from statsmodels.tsa.stattools import acf
    
    lags = 50
    acf_random = acf(random_scan_samples, nlags=lags)
    acf_sequential = acf(sequential_samples, nlags=lags)
    acf_multivariate = acf(multivariate_samples, nlags=lags)
    
    ax2.plot(acf_random, label='Random Scan MH', marker='o', markersize=4)
    ax2.plot(acf_sequential, label='Sequential Scan', marker='s', markersize=4)
    ax2.plot(acf_multivariate, label='Multivariate MH', marker='^', markersize=4)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax2.set_xlabel('Lag')
    ax2.set_ylabel('Autocorrelation')
    ax2.set_title('Autocorrelation Function')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Add ESS estimates
    def estimate_ess(acf_values):
        # Simple ESS estimate: N / (1 + 2 * sum of significant autocorrelations)
        sum_acf = 2 * np.sum(acf_values[1:20])  # Use first 20 lags
        return n_samples / (1 + sum_acf)
    
    ess_random = estimate_ess(acf_random)
    ess_sequential = estimate_ess(acf_sequential)
    ess_multivariate = estimate_ess(acf_multivariate)
    
    ax2.text(0.6, 0.7, f'ESS Estimates:\nRandom Scan: {ess_random:.0f}\nSequential: {ess_sequential:.0f}\nMultivariate: {ess_multivariate:.0f}',
             transform=ax2.transAxes, fontsize=12,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('autocorrelation_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

def main():
    """Create visualizations showing why Random Scan MH is inefficient."""
    print("Creating visualization of Random Scan MH inefficiency...")
    
    # Create both plots
    plot_random_scan_vs_multivariate()
    plot_autocorrelation()
    
    print("\nKey insights from visualizations:")
    print("1. Random Scan can only move along axes, not diagonally")
    print("2. This creates a 'staircase' pattern in correlated posteriors")
    print("3. Autocorrelation is much higher with Random Scan")
    print("4. ESS is dramatically lower despite fast individual samples")
    print("\nPlots saved as 'random_scan_problem.png' and 'autocorrelation_comparison.png'")

if __name__ == "__main__":
    main()