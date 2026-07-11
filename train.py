from agent import Agent
from game import SnakeGameAI
from helper import plot
import os
import glob
import re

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

agent = Agent()
game = SnakeGameAI()

best_model, record = get_latest_model()
if best_model:
    if agent.model.load(best_model):
        print(f"Loaded model {best_model} with record {record}. Continuing training...")
        agent.n_games = record
    else:
        print("Failed to load model. Starting from scratch.")
        record = 0
else:
    print("No saved models found. Starting training from scratch.")
    record = 0

plot_scores = []
plot_mean_scores = []

total_score = 0

while True:

    state_old = agent.get_state(game)

    final_move = agent.get_action(state_old)

    reward, done, score = game.play_step(final_move)

    state_new = agent.get_state(game)

    agent.train_short_memory(
        state_old,
        final_move,
        reward,
        state_new,
        done
    )

    agent.remember(
        state_old,
        final_move,
        reward,
        state_new,
        done
    )

    if done:

        game.reset()

        agent.n_games += 1

        agent.train_long_memory()

        if score > record:
            record = score
            agent.model.save(f"model_{record}.pth")

        print(
            f"Game: {agent.n_games} | "
            f"Score: {score} | "
            f"Record: {record}"
        )

        plot_scores.append(score)

        total_score += score

        mean_score = total_score / agent.n_games

        plot_mean_scores.append(mean_score)

        plot(plot_scores, plot_mean_scores)