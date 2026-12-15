import numpy as np

def mc_control_exploring_starts(env: dict, n_states: int, n_actions: int, gamma: float, n_episodes: int, max_steps: int = 100, seed: int = 42) -> tuple:
    """
    First-visit Monte Carlo control with exploring starts.
    
    Args:
        env: dict mapping (state, action) -> (next_state, reward, done)
        n_states: number of states
        n_actions: number of actions
        gamma: discount factor
        n_episodes: number of episodes to run
        max_steps: max steps per episode
        seed: random seed for reproducibility
    
    Returns:
        Q: np.ndarray of shape (n_states, n_actions) with action-value estimates
        policy: np.ndarray of shape (n_states,) with greedy policy
    """
    np.random.seed(seed)

    Q = np.zeros((n_states,n_actions))
    N = np.zeros((n_states,n_actions))

    policy = np.random.randint(n_actions,size = n_states)

    for _ in range(n_episodes):
        s = np.random.randint(n_states)
        a = np.random.randint(n_actions)
        episode = []

        for _ in range(max_steps):
            if (s,a) not in env:
                break
            next_s, reward, done = env[(s,a)]
            episode.append((s,a,reward))
            if done:
                break
            
            s = next_s
            a = policy[s]

        first_visit = {}
        for t,(s,a,r) in enumerate(episode):
            if (s,a) not in first_visit:
                first_visit[(s,a)] = t
        
        G = 0.0
        for t in range(len(episode)-1,-1,-1):
            s,a,r = episode[t]
            G = r + gamma*G
            if first_visit[(s,a)] == t:
                N[s,a] += 1
                Q[s,a] += (G - Q[s,a]) / N[s,a]
                policy[s] = np.argmax(Q[s])

    return (Q,policy)












