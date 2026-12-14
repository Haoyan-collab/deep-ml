import numpy as np


def thompson_select(alphas, betas, rng):
    # TODO: one rng.beta draw per arm, argmax
    rwd = rng.beta(alphas,betas)
    return np.argmax(rwd)

def thompson_update(alphas, betas, arm, reward):
    if reward:
        alphas[arm] += 1
    else:
        betas[arm] += 1


def run_thompson(true_probs, steps, rng):
    # TODO: {'rewards', 'counts', 'regret'}
    true_probs = np.asarray(true_probs)
    k = len(true_probs)

    alphas = np.ones(k)
    betas = np.ones(k)
    counts = np.zeros(k)
    rewards = []

    for _ in range(steps):
        arm = thompson_select(alphas,betas,rng)
        reward = int(rng.random()<true_probs[arm])
        rewards.append(reward)
        counts[arm] += 1
        thompson_update(alphas,betas,arm,reward)
    
    regret = steps*max(true_probs) - counts @ true_probs.T
    return {
    'rewards': rewards,
    'counts': counts.tolist(),
    'regret': float(regret)
    }


def run_epsilon_greedy(true_probs, steps, epsilon, rng):
    # TODO: same contract; exploration coin, then arm, then reward
    true_probs = np.asarray(true_probs)
    k = len(true_probs)
    estimates = np.zeros(k)
    counts = np.zeros(k,dtype=int)
    rewards = []
    for _ in range(steps):
        u = rng.random()
        if u < epsilon:
            arm = rng.integers(k)
        else:
            arm = np.argmax(estimates)
        
        reward = int(rng.random()<true_probs[arm])
        rewards.append(reward)
        counts[arm] += 1
        estimates[arm] += (reward-estimates[arm])/counts[arm]
    regret = steps * np.max(true_probs) - counts @ true_probs
    return {
        'rewards': rewards,
        'counts': counts.tolist(),
        'regret': float(regret)
    }

def compare(true_probs, steps, epsilon, seed):
    ts = run_thompson(
        true_probs, steps, np.random.default_rng(seed)
    )

    eg = run_epsilon_greedy(
        true_probs, steps, epsilon, np.random.default_rng(seed)
    )

    return {
        'thompson': ts['regret'],
        'epsilon_greedy': eg['regret']
    }
