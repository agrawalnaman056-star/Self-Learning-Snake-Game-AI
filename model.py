import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class Linear_QNet(nn.Module):

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        self.linear1 = nn.Linear(
            input_size,
            hidden_size
        )

        self.linear2 = nn.Linear(
            hidden_size,
            hidden_size
        )

        self.linear3 = nn.Linear(
            hidden_size,
            output_size
        )

    def forward(self, x):

        x = F.relu(
            self.linear1(x)
        )

        x = F.relu(
            self.linear2(x)
        )

        x = self.linear3(x)

        return x

    def save(self, file_name="model.pth"):

        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_folder_path = os.path.join(base_dir, "model")

        if not os.path.exists(
            model_folder_path
        ):
            os.makedirs(
                model_folder_path
            )

        file_name = os.path.join(
            model_folder_path,
            file_name
        )

        torch.save(
            self.state_dict(),
            file_name
        )

    def load(self, file_name="model.pth"):

        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_folder_path = os.path.join(base_dir, "model")

        if not os.path.dirname(file_name):
            file_name = os.path.join(
                model_folder_path,
                file_name
            )

        if os.path.exists(file_name):
            device = next(self.parameters()).device
            self.load_state_dict(
                torch.load(file_name, map_location=device)
            )
            return True

        return False


class QTrainer:

    def __init__(
        self,
        model,
        lr,
        gamma
    ):

        self.lr = lr

        self.gamma = gamma

        self.model = model

        self.optimizer = optim.Adam(
            model.parameters(),
            lr=self.lr
        )

        self.criterion = nn.MSELoss()

    def train_step(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        state = torch.tensor(
            np.array(state),
            dtype=torch.float
        )

        next_state = torch.tensor(
            np.array(next_state),
            dtype=torch.float
        )

        action = torch.tensor(
            np.array(action),
            dtype=torch.long
        )

        reward = torch.tensor(
            np.array(reward),
            dtype=torch.float
        )

        # Single Sample
        if len(state.shape) == 1:

            state = torch.unsqueeze(
                state,
                0
            )

            next_state = torch.unsqueeze(
                next_state,
                0
            )

            action = torch.unsqueeze(
                action,
                0
            )

            reward = torch.unsqueeze(
                reward,
                0
            )

            done = (done,)

        # Predicted Q values
        pred = self.model(state)

        # Clone and detach to avoid backpropagating through target values
        target = pred.clone().detach()

        # Get max Q for next states
        with torch.no_grad():
            next_pred = self.model(next_state)
            max_next_q = torch.max(next_pred, dim=1)[0]

        # Convert done to a tensor of type boolean
        if isinstance(done, tuple):
            done_tensor = torch.tensor(done, dtype=torch.bool, device=state.device)
        else:
            done_tensor = torch.tensor(np.array(done), dtype=torch.bool, device=state.device)

        # target Q values: reward + gamma * max_next_q (only for non-done states)
        target_q = reward + self.gamma * max_next_q
        target_q = torch.where(done_tensor, reward, target_q)

        # Get the index of the action taken
        action_indices = torch.argmax(action, dim=1)

        # Update the target values at the action indices
        target.scatter_(1, action_indices.unsqueeze(1), target_q.unsqueeze(1))

        self.optimizer.zero_grad()

        loss = self.criterion(
            target,
            pred
        )

        loss.backward()

        self.optimizer.step()