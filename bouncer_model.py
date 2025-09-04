# bouncer_model.py

import numpy as np
import math
from simulator import create_person_generator

class BouncerModel:
    """
    Implements the high-performance admission logic using a Multi-Attribute
    Utility Theory (MAUT) model combined with a robust probabilistic
    decision-making process.
    """
    def __init__(self, constraints, attribute_statistics, hyperparams):
        """
        Initializes the BouncerModel.

        Args:
            constraints (list): List of attribute constraints.
            attribute_statistics (dict): Dictionary of attribute frequencies and correlations.
            hyperparams (dict): Dictionary of tunable hyperparameters.
        """
        self.hyperparams = hyperparams
        self.club_capacity = 1000
        self.max_rejections = 20000
        self.constraints = {c['attribute']: c['minCount'] for c in constraints}
        self.stats = attribute_statistics
        self.attribute_ids = sorted(self.stats['relativeFrequencies'].keys())
        self.num_attributes = len(self.attribute_ids)

        # Pre-compute a sample of the population for threshold calculation.
        num_samples = int(self.hyperparams['threshold_samples'])
        simulator = create_person_generator(self.stats)
        self.person_sample = [next(simulator) for _ in range(num_samples)]

    def _calculate_endgame_utility(self, person_attributes, game_state):
        """A simplified, ruthless utility function for the endgame."""
        admitted_count, _, counts = game_state
        utility = 0.0
        remaining_slots = self.club_capacity - admitted_count
        if remaining_slots <= 0: return -1.0

        for attr, has_attr in person_attributes.items():
            if has_attr:
                deficit = self.constraints.get(attr, 0) - counts.get(attr, 0)
                if deficit > 0:
                    utility += (deficit / remaining_slots)
        return utility

    def calculate_utility(self, person_attributes, game_state):
        """
        Calculates the utility of admitting a person, switching to simpler logic
        in the endgame.
        """
        # --- THE FIX: Unpack game_state to define 'counts' ---
        admitted_count, _, counts = game_state
        
        endgame_starts_at = self.club_capacity * self.hyperparams['endgame_threshold']

        if admitted_count >= endgame_starts_at:
            return self._calculate_endgame_utility(person_attributes, game_state)

        # --- Mid-game MAUT Logic ---
        primary_weights = {}
        for attr in self.attribute_ids:
            needed = self.constraints.get(attr, 0)
            current = counts.get(attr, 0) # This line now works correctly
            remaining_slots = self.club_capacity - admitted_count
            deficit = needed - current

            if deficit <= 0:
                value = -1 * (abs(deficit) + 1) / self.club_capacity
            else:
                if remaining_slots <= 0: urgency = float('inf')
                else: urgency = (deficit / remaining_slots) ** self.hyperparams['urgency_exponent']
                rarity = (1 / self.stats['relativeFrequencies'][attr]) ** self.hyperparams['rarity_exponent']
                value = urgency * rarity
            primary_weights[attr] = value

        utility = 0.0
        for attr, has_attr in person_attributes.items():
            if has_attr: utility += primary_weights.get(attr, 0)
        
        # Interaction effects
        for i in range(self.num_attributes):
            for j in range(i + 1, self.num_attributes):
                attr1 = self.attribute_ids[i]
                attr2 = self.attribute_ids[j]
                if person_attributes.get(attr1) and person_attributes.get(attr2):
                    v1 = primary_weights.get(attr1, 0)
                    v2 = primary_weights.get(attr2, 0)
                    if v1 > 0 and v2 > 0:
                        rho = self.stats['correlations'].get(attr1, {}).get(attr2, 0)
                        utility += -self.hyperparams['correlation_factor'] * rho * (v1 + v2) / 2
        return utility

    def make_decision(self, person_attributes, game_state):
        """
        Makes the admission decision using the original, high-performing
        probabilistic method.
        """
        admitted_count, _, counts = game_state
        remaining_slots = self.club_capacity - admitted_count

        if remaining_slots <= 0: return False

        # 1. Deterministic Rule: Force acceptance if necessary to avoid failure.
        for attr, needed in self.constraints.items():
            deficit = needed - counts.get(attr, 0)
            if deficit > 0 and deficit >= remaining_slots:
                if person_attributes.get(attr):
                    return True

        # 2. Probabilistic Rule:
        utility = self.calculate_utility(person_attributes, game_state)
        
        # Estimate the distribution of future scores and find the median.
        future_scores = [self.calculate_utility(p, game_state) for p in self.person_sample]
        threshold = np.median(future_scores)

        # Normalize utility against the threshold.
        normalized_utility = utility - threshold
        
        # Use selectivity to scale the steepness of the probability curve.
        selectivity = self.hyperparams.get('selectivity', 1.0)
        exp_input = -selectivity * normalized_utility
        
        # Clamp the input to avoid math overflow errors.
        exp_input = max(-100.0, min(100.0, exp_input))
        
        # Convert to a probability using the logistic (sigmoid) function.
        acceptance_prob = 1 / (1 + math.exp(exp_input))
        
        # Make the final decision based on this probability.
        return np.random.rand() < acceptance_prob