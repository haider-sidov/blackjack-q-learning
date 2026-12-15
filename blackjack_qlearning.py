import random
import gymnasium as gym
import torch
import matplotlib.pyplot as plt

seed = 42
random.seed(seed)
torch.manual_seed(seed)

env = gym.make("Blackjack-v1", sab=True)
env.action_space.seed(seed)

episodes = 500000
alpha = 0.01
gamma = 1.0
epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = (epsilon - epsilon_min) / (episodes * 0.6)

Q = torch.zeros((32, 11, 2, 2))


def get_index(state):
    return int(state[0]), int(state[1]), int(state[2])


def choose_action(state, epsilon):
    if random.random() < epsilon:
        return random.randint(0, 1)
    return torch.argmax(Q[get_index(state)]).item()


def train():
    global epsilon
    rewards = torch.zeros(episodes)
    errors = torch.zeros(episodes)

    for ep in range(episodes):
        if ep == 0:
            state, _ = env.reset(seed=seed)
        else:
            state, _ = env.reset()
        done = False
        total = 0
        error_sum = 0
        steps = 0

        while not done:
            action = choose_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            s = get_index(state)
            if terminated:
                target = torch.tensor(float(reward))
            else:
                target = reward + gamma * torch.max(Q[get_index(next_state)])

            td_error = target - Q[s][action]
            Q[s][action] += alpha * td_error

            state = next_state
            total += reward
            error_sum += abs(td_error.item())
            steps += 1

        rewards[ep] = total
        errors[ep] = error_sum / steps
        epsilon = max(epsilon_min, epsilon - epsilon_decay)

        if (ep + 1) % 50000 == 0:
            avg = rewards[ep - 49999:ep + 1].mean().item()
            print("episode", ep + 1, "avg reward", round(avg, 4), "epsilon", round(epsilon, 3))

    return rewards, errors


def q_policy(state):
    return choose_action(state, 0)


def random_policy(state):
    return random.randint(0, 1)


def simple_policy(state):
    return 1 if state[0] < 17 else 0


def evaluate(policy, n=100000):
    results = torch.zeros(n)
    for i in range(n):
        if i == 0:
            state, _ = env.reset(seed=seed + 1)
        else:
            state, _ = env.reset()
        done = False
        while not done:
            state, reward, terminated, truncated, _ = env.step(policy(state))
            done = terminated or truncated
        results[i] = reward
    win = (results > 0).float().mean().item() * 100
    draw = (results == 0).float().mean().item() * 100
    loss = (results < 0).float().mean().item() * 100
    return win, draw, loss, results.mean().item()


def moving_average(x, w):
    c = torch.cumsum(x.double(), dim=0)
    return (c[w:] - c[:-w]) / w


def plot_training(rewards, errors):
    w = 10000
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(w, episodes), moving_average(rewards, w))
    plt.xlabel("Episode")
    plt.ylabel("Average reward")
    plt.title("Average reward (last 10000 episodes)")
    plt.grid()
    plt.tight_layout()
    plt.savefig("average_reward.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    plt.plot(torch.cumsum(rewards, dim=0))
    plt.xlabel("Episode")
    plt.ylabel("Cumulative reward")
    plt.title("Cumulative reward")
    plt.grid()
    plt.tight_layout()
    plt.savefig("cumulative_reward.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    plt.plot(range(w, episodes), moving_average(errors, w))
    plt.xlabel("Episode")
    plt.ylabel("Average |TD error|")
    plt.title("TD error during training")
    plt.grid()
    plt.tight_layout()
    plt.savefig("td_error.png", dpi=150)
    plt.close()


def plot_policy():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    titles = ["No usable ace", "Usable ace"]
    for ace in range(2):
        policy = torch.argmax(Q[12:22, 1:11, ace], dim=2)
        ax = axes[ace]
        ax.imshow(policy, origin="lower", cmap="coolwarm", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                text = "H" if policy[i, j] == 1 else "S"
                ax.text(j, i, text, ha="center", va="center", color="white")
        ax.set_xticks(range(10))
        ax.set_xticklabels(["A", 2, 3, 4, 5, 6, 7, 8, 9, 10])
        ax.set_yticks(range(10))
        ax.set_yticklabels(range(12, 22))
        ax.set_xlabel("Dealer card")
        ax.set_ylabel("Player sum")
        ax.set_title(titles[ace] + " (H = hit, S = stick)")
    plt.tight_layout()
    plt.savefig("policy.png", dpi=150)
    plt.close()


rewards, errors = train()
torch.save(Q, "q_table.pt")
plot_training(rewards, errors)
plot_policy()

for name, policy in [("Random", random_policy), ("Stick on 17", simple_policy), ("Q-Learning", q_policy)]:
    win, draw, loss, avg = evaluate(policy)
    print(f"{name}: win {win:.2f}% draw {draw:.2f}% loss {loss:.2f}% avg reward {avg:.4f}")

env.close()
