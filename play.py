import torch
import os
import glob
import re
from agent import Agent
from game import SnakeGameAI

def get_latest_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_folder_path = os.path.join(base_dir, "model")
    model_files = glob.glob(os.path.join(model_folder_path, "model_*.pth"))
    if not model_files:
        return None, 0
    
    records = []
    for f in model_files:
        match = re.search(r'model_(\d+)\.pth', f)
        if match:
            records.append((int(match.group(1)), f))
    
    if not records:
        return None, 0
    
    records.sort(reverse=True, key=lambda x: x[0])
    return records[0][1], records[0][0]

def play():
    agent = Agent()
    game = SnakeGameAI()

    best_model, record = get_latest_model()
    if best_model:
        if agent.model.load(best_model):
            print(f"Successfully loaded best model {best_model} with record {record}!")
        else:
            print("Failed to load model.")
            return
    else:
        print("No trained models found in the model/ directory.")
        return

    # Disable exploration and training
    agent.model.eval()

    print("AI playing... Close the Pygame window or press Ctrl+C in terminal to stop.")
    
    try:
        while True:
            # 1. Get current state
            state = agent.get_state(game)
            
            # 2. Get action from the model (greedy, no epsilon)
            state_tensor = torch.tensor(state, dtype=torch.float)
            with torch.no_grad():
                prediction = agent.model(state_tensor)
                move = torch.argmax(prediction).item()
            
            final_move = [0, 0, 0]
            final_move[move] = 1
            
            # 3. Perform step
            _, done, score = game.play_step(final_move)
            
            if done:
                print(f"Game Finished! Score: {score}")
                game.reset()
    except KeyboardInterrupt:
        print("\nStopping...")

if __name__ == "__main__":
    play()
