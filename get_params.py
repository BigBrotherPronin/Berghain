import requests
import json

BASE_URL = "https://berghain.challenges.listenlabs.ai/new-game?scenario=1&playerId=de7a46b2-7cdf-4055-8e21-c35bc3037ebc" # Replace with the actual base URL of the game API
PLAYER_ID = "de7a46b2-7cdf-4055-8e21-c35bc3037ebc"

def fetch_and_save_params(scenario_id):
    """Fetches game parameters for a scenario and saves them to a file."""
    try:
        url = f"{BASE_URL}/new-game?scenario={scenario_id}&playerId={PLAYER_ID}"
        response = requests.get(url)
        response.raise_for_status()  # Raises an exception for bad status codes

        params = response.json()
        
        # The game has started, but we don't need to play it now.
        # We just want the parameters.
        game_id = params.get("gameId")
        print(f"Successfully started game {game_id} for scenario {scenario_id}.")

        filepath = f"config/scenario_{scenario_id}_params.json"
        with open(filepath, 'w') as f:
            json.dump(params, f, indent=4)
        print(f"Parameters for scenario {scenario_id} saved to {filepath}")

    except requests.exceptions.RequestException as e:
        print(f"Error fetching data for scenario {scenario_id}: {e}")

if __name__ == "__main__":
    for i in range(1, 4):
        fetch_and_save_params(i)