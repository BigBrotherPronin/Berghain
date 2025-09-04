# tune.py

import json
import numpy as np
import os
import joblib
from skopt import gp_minimize, load, dump
from skopt.space import Real, Integer

from simulator import create_person_generator
from bouncer_model import BouncerModel

class CheckpointSaver:
    def __init__(self, checkpoint_path):
        self.checkpoint_path = checkpoint_path

    def __call__(self, result):
        print(f"✅ Iteration {len(result.x_iters)} complete. Best score so far: {result.fun:.2f}. Saving progress...")
        try:
            dump(result, self.checkpoint_path, compress=9)
        except Exception as e:
            print(f"🚨 Error saving checkpoint: {e}")

SCENARIO_PARAMS = None
SIMULATIONS_PER_RUN = 50
result = None

def objective(hyperparams_list):
    global SCENARIO_PARAMS, SIMULATIONS_PER_RUN, result

    params_dict = {
        'urgency_exponent': hyperparams_list[0],
        'rarity_exponent': hyperparams_list[1],
        'correlation_factor': hyperparams_list[2],
        'selectivity': hyperparams_list[3],
        'endgame_threshold': hyperparams_list[4],
        'threshold_samples': int(hyperparams_list[5])
    }

    print(f"\n🧪 Testing Params: {params_dict}")
    
    # **THE FIX**: Pass 'attributeStatistics' directly, not the whole SCENARIO_PARAMS.
    model = BouncerModel(
        SCENARIO_PARAMS['constraints'],
        SCENARIO_PARAMS['attributeStatistics'],
        params_dict
    )
    
    person_generator = create_person_generator(SCENARIO_PARAMS['attributeStatistics'])
    rejection_counts = []
    
    # Use a simpler, but effective, early stopping rule from your original code.
    best_score_so_far = result.fun if result and hasattr(result, 'fun') else 2000

    for i in range(SIMULATIONS_PER_RUN):
        rejections = run_single_game_simulation(model, person_generator)
        rejection_counts.append(rejections)
        print(f"  Running Sim {i+1}/{SIMULATIONS_PER_RUN} | Last Rejections: {rejections}", end='\r')
        
        # Check for early exit halfway through the simulation run.
        if i == 24:
            current_avg = np.mean(rejection_counts)
            if current_avg > best_score_so_far * 1.25 and current_avg > 1500:
                print(f"\n  🔪 Stopping early, avg rejections ({current_avg:.0f}) are unpromising.")
                return current_avg

    avg_rejections = np.mean(rejection_counts)
    print(f"--> Completed Run. Avg Rejections: {avg_rejections:.2f}                        ")
    return avg_rejections

def run_single_game_simulation(bouncer_model, person_generator):
    """Executes one full simulation of the Berghain Challenge."""
    admitted_count, rejected_count = 0, 0
    counts = {attr: 0 for attr in bouncer_model.attribute_ids}

    while admitted_count < bouncer_model.club_capacity and rejected_count < bouncer_model.max_rejections:
        person = next(person_generator)
        game_state = (admitted_count, rejected_count, counts)
        decision = bouncer_model.make_decision(person, game_state)
        if decision:
            admitted_count += 1
            for attr, has_attr in person.items():
                if has_attr: counts[attr] += 1
        else:
            rejected_count += 1
            
    constraints_met = all(counts.get(attr, 0) >= needed for attr, needed in bouncer_model.constraints.items())
    return rejected_count if admitted_count == bouncer_model.club_capacity and constraints_met else bouncer_model.max_rejections

def tune_hyperparameters(scenario_id):
    """Main function to set up and run the Bayesian optimization process."""
    global SCENARIO_PARAMS, result
    print(f"\n--- Running Bayesian Optimization for Scenario {scenario_id} ---")

    with open(f'config/scenario_{scenario_id}_params.json', 'r') as f:
        SCENARIO_PARAMS = json.load(f)

    search_space = [
        Real(0.1, 3.0, name='urgency_exponent'),
        Real(0.1, 3.0, name='rarity_exponent'),
        Real(-2.0, 2.0, name='correlation_factor'),
        Real(0.1, 5.0, name='selectivity'),
        Real(0.85, 0.99, name='endgame_threshold'),
        Integer(100, 1000, name='threshold_samples')
    ]

    checkpoint_path = f"config/scenario_{scenario_id}_optimizer_checkpoint.pkl"

    try:
        result = load(checkpoint_path)
        print(f"✅ Resumed optimizer state from checkpoint. Completed {len(result.x_iters)} runs.")
    except (FileNotFoundError, EOFError, joblib.externals.loky.process_executor.TerminatedWorkerError, AttributeError, ValueError):
        print("🏁 Could not load checkpoint. Starting a new optimization run.")
        result = None
    except Exception as e:
        print(f"🚨 An unexpected error occurred loading the checkpoint: {e}. Starting new run.")

    checkpoint_saver = CheckpointSaver(checkpoint_path)
    
    n_total_calls = 75
    n_completed = len(result.x_iters) if result else 0
    n_remaining = n_total_calls - n_completed

    if n_remaining > 0:
        print(f"🏃‍♂️ Starting optimization for {n_remaining} more calls.")
        result = gp_minimize(
            func=objective,
            dimensions=search_space,
            x0=result.x_iters if result else None,
            y0=result.func_vals if result else None,
            n_calls=n_remaining,
            n_initial_points=max(0, 15 - n_completed),
            random_state=123,
            verbose=False,
            callback=checkpoint_saver
        )
    else:
        print("🏁 Optimization has already completed the target number of runs.")

    print("\n--- ✅ Optimization complete. ---")
    best_params = dict(zip([s.name for s in search_space], result.x))
    output_path = f'config/scenario_{scenario_id}_optimal_hyperparams.json'

    with open(output_path, 'w') as f:
        json.dump(best_params, f, indent=4)

    print(f"\n💾 Optimal hyperparameters saved to {output_path}")
    print(f"🏆 Best parameters found: {json.dumps(best_params, indent=2)}")
    print(f"📉 Lowest average rejections achieved: {result.fun:.2f}")

if __name__ == '__main__':
    tune_hyperparameters(1)