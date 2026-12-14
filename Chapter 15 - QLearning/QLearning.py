
from pathlib import Path
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

# Create the environment
env = gym.make("FrozenLake-v1", is_slippery=True)
rng = np.random.default_rng(42)

print("Observation space:", env.observation_space)
print("Action space:", env.action_space)

# Initialize Q-table
Q = np.zeros((env.observation_space.n, env.action_space.n))

# Training parameters
alpha = 0.1
gamma = 0.99
epsilon = 1.0
episodes = 30000
rewards = []

# Train the agent
for episode in range(episodes):
    state, _ = env.reset(seed=42 if episode == 0 else None)
    done = False
    total_reward = 0

    while not done:
        if rng.random() < epsilon:
            action = int(rng.integers(4))
        else:
            action = int(np.argmax(Q[state]))

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        future_reward = 0 if done else np.max(Q[next_state])

        Q[state, action] += alpha * (
            reward + gamma * future_reward - Q[state, action]
        )

        state = next_state
        total_reward += reward

    rewards.append(total_reward)
    epsilon = max(0.05, epsilon * 0.9997)

# Display the final Q-table
print("\nFinal Q-table:")
print(np.round(Q, 3))

# Display learned policy
def display_policy(q_table):
    arrows = np.array(["←", "↓", "→", "↑"])
    policy = arrows[np.argmax(q_table, axis=1)].reshape(4, 4)

    layout = env.unwrapped.desc.astype(str)
    policy[layout == "H"] = "H"
    policy[layout == "G"] = "G"

    return policy

print("\nLearned policy:")
print(display_policy(Q))

# Test the agent without exploration
successes = 0

for episode in range(100):
    state, _ = env.reset(seed=1000 + episode)
    done = False

    while not done:
        action = int(np.argmax(Q[state]))
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        if reward == 1:
            successes += 1

print(f"\nTest success rate: {successes}%")

# Save the trained Q-table
np.save(HERE / "trained_q_table.npy", Q)

# Extension: visualize learning progress
window = 500
moving_average = np.convolve(
    rewards, np.ones(window) / window, mode="valid"
)

plt.figure(figsize=(9, 5))
plt.plot(
    np.arange(window, episodes + 1),
    moving_average
)
plt.xlabel("Training Episode")
plt.ylabel("Average Reward")
plt.title("Q-Learning Progress in FrozenLake")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(HERE / "QLearning_Progress.png", dpi=300)
plt.show()

env.close()
