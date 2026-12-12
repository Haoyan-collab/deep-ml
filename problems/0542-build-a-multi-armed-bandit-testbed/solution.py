import numpy as np

def create_bandit_testbed(k: int, num_pulls: int, seed: int = 42) -> tuple:
    """
    Build a k-armed bandit testbed and simulate pulling each arm.
    
    Args:
        k: Number of arms
        num_pulls: Number of times to pull each arm
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (true_values, sample_means, optimal_arm)
    """
    np.random.seed(seed)
    true_v = np.random.normal(0,1,size=k)
    sample = []
    for a in range(k):
        rewards = np.random.normal(
            loc=true_v[a],
            scale=1,
            size=num_pulls
        )
        sample.append(np.mean(rewards))

    optimal = np.argmax(true_v)
    true_v = np.round(true_v, 4).tolist()
    sample = np.round(sample, 4).tolist()
    return (true_v,sample,int(optimal))

