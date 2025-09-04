# file: simulator.py

import numpy as np
import json
from scipy.stats import norm

def create_person_generator(stats):
    """
    Creates a generator that yields synthetic 'person' objects (attribute dicts)
    that match the given attribute statistics.

    This uses a Gaussian copula approach:
    1. Generate multivariate normal data with a specified correlation matrix.
    2. Apply the inverse normal CDF (probit function) to the marginals to get
       correlated uniform variables.
    3. Threshold the uniform variables based on the desired binary attribute
       frequencies to get correlated binary variables.

    Args:
        stats (dict): The 'attributeStatistics' dictionary from the game API.

    Yields:
        dict: A dictionary representing a person's attributes, e.g.,
              {'young': True, 'well_dressed': False}.
    """
    # Ensure a consistent order of attributes for all matrix operations
    attribute_ids = sorted(stats['relativeFrequencies'].keys())
    num_attributes = len(attribute_ids)
    
    # Marginal probabilities (p_j) for each attribute
    marginals = np.array([stats['relativeFrequencies'][attr] for attr in attribute_ids])
    
    # Build the full correlation matrix from the API data
    corr_matrix = np.identity(num_attributes)
    for i, attr1 in enumerate(attribute_ids):
        for j, attr2 in enumerate(attribute_ids):
            if i < j:
                # Correlations are provided in a nested dictionary
                corr = stats['correlations'].get(attr1, {}).get(attr2, 0)
                corr_matrix[i, j] = corr_matrix[j, i] = corr

    # Cholesky decomposition requires the matrix to be positive semi-definite.
    # Numerical instability can sometimes violate this, so we find the nearest
    # valid matrix if the decomposition fails.
    try:
        cholesky_factor = np.linalg.cholesky(corr_matrix)
    except np.linalg.LinAlgError:
        print("Warning: Correlation matrix is not positive definite. Finding nearest valid matrix.")
        eigvals, eigvecs = np.linalg.eigh(corr_matrix)
        eigvals[eigvals < 0] = 1e-6 # Use a small epsilon to ensure definiteness
        # Reconstruct the matrix: C' = V * diag(max(λ, 0)) * V^T
        corr_matrix = eigvecs @ np.diag(eigvals) @ eigvecs.T
        # Ensure the diagonal is exactly 1
        np.fill_diagonal(corr_matrix, 1.0)
        cholesky_factor = np.linalg.cholesky(corr_matrix)

    # This is the generator function. It can be called indefinitely to produce new people.
    while True:
        # 1. Generate uncorrelated standard normal random variables (N(0, 1))
        uncorrelated_normals = np.random.randn(num_attributes)
        
        # 2. Induce correlation using the Cholesky factor: L * Z
        correlated_normals = cholesky_factor @ uncorrelated_normals
        
        # 3. Apply the inverse normal CDF (probit) to get correlated uniform variables
        correlated_uniforms = norm.cdf(correlated_normals)
        
        # 4. Apply thresholds (the marginal frequencies) to get correlated binary attributes
        binary_attributes = (correlated_uniforms < marginals).astype(bool)
        
        # 5. Format as a dictionary and yield to the caller
        person = {attr_id: val for attr_id, val in zip(attribute_ids, binary_attributes)}
        yield person

if __name__ == '__main__':
    # Example of how to use the generator
    print("--- Testing Simulator for Scenario 1 ---")
    with open('config/scenario_1_params.json', 'r') as f:
        params = json.load(f)
    
    stats = params
    person_generator = create_person_generator(stats)
    
    print("Generating 5 sample people:")
    for i in range(5):
        print(f"Person {i+1}: {next(person_generator)}")