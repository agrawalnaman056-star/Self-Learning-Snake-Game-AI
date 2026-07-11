# Self-Learning-Snake-Game-AI
A Deep Reinforcement Learning based Snake Game AI that learns to play autonomously using Deep Q-Network (DQN), Experience Replay, and PyTorch.


# 🐍 Snake AI - Deep Reinforcement Learning Game Playing Agent

## 📌 Overview

This project implements an intelligent Snake Game Playing Agent using Deep Reinforcement Learning (Deep Q-Learning).

Instead of manually programming the game strategy, the AI learns by interacting with the environment, receiving rewards and penalties, storing previous experiences, and continuously improving its gameplay over thousands of games.

The trained model eventually learns how to survive longer, avoid collisions, and maximize its score.

---

## Features

- Self-learning AI Agent
- Deep Q-Network (DQN)
- Experience Replay Memory
- Epsilon-Greedy Exploration
- Automatic Model Saving
- Continue Training from Saved Models
- Play Mode using Trained Model
- Live Training Score Graph
- Real-Time Snake Game Visualization

---

## How the Agent Learns

The AI observes the game state using 11 input features:

- Danger Straight
- Danger Left
- Danger Right
- Moving Left
- Moving Right
- Moving Up
- Moving Down
- Food Left
- Food Right
- Food Up
- Food Down

Based on these observations, the model predicts one of three actions:

- Move Straight
- Turn Right
- Turn Left

The agent learns using rewards:

- +20 → Eat Food
- -20 → Collision
- -0.1 → Every Movement

The objective is to maximize the cumulative future reward.

---

## Neural Network Architecture

Input Layer:
11 Features

↓

Hidden Layer:
512 Neurons (ReLU)

↓

Hidden Layer:
512 Neurons (ReLU)

↓

Output Layer:
3 Q-Values (Actions)

---

## Reinforcement Learning Techniques

- Deep Q-Learning (DQN)
- Bellman Equation
- Experience Replay
- Epsilon-Greedy Exploration
- Reward Optimization
- Discount Factor (Gamma)
- Adam Optimizer
- Mean Squared Error Loss

---

## Tech Stack

- Python
- PyTorch
- Pygame
- NumPy
- Matplotlib

---

## Project Structure

agent.py
game.py
model.py
train.py
play.py
helper.py
requirements.txt
model/

---

## Installation

Clone the repository

pip install -r requirements.txt

---

## Train the Model

python train.py

---

## Run the Trained Agent

python play.py

---

## Future Improvements

- Double DQN
- Dueling DQN
- Prioritized Experience Replay
- CNN-based State Representation
- TensorBoard Integration
- Hyperparameter Optimization

---

## Learning Outcomes

This project helped me understand:

- Reinforcement Learning
- Deep Q-Learning
- Neural Networks
- Experience Replay
- Exploration vs Exploitation
- Reward Engineering
- AI Decision Making

---

## Author

Naman Agrawal

Machine Learning | Deep Learning | Artificial Intelligence
