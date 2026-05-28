
import numpy as np
import itertools
import argparse
import md4_network

def sample(L, V, gt_probs):
    states = list(itertools.product(range(1, V + 1), repeat=L))
    idx = np.random.choice(len(states), p=gt_probs)
    return np.array(states[idx], dtype=int)

def perturb(seq, t):
    keep_mask = (np.random.rand(*seq.shape) > t)   
    return seq * keep_mask.astype(int)                 

def bound(L, V, lookup, gt_probs, n_samples=1_000_000, report_every=100_000):
    loss_sum   = 0.0     
    token_cnt  = 0       

    print(f"Starting Bound Estimation for L={L}, V={V} with {n_samples:,} samples...")

    for n in range(1, n_samples + 1):
        token_cnt += 1
        x1 = sample(L, V, gt_probs)    
        
        # Draw t uniformly from U(0,1). 
        # t represents probability of keeping the token in our formulation
        t  = np.random.rand()          
        xt = perturb(x1, 1.0 - t)            

        if (xt != 0).all():            
            continue

        probs = lookup[tuple(xt)]
        inv = 1.0 / (1.0 - t)          

        # Accumulate loss over the whole sequence
        for idx in range(L):
            if xt[idx] == 0:
                loss_sum += -inv * np.log(probs[idx, x1[idx] - 1])
        
        if report_every and n % report_every == 0:
            print(f"step {n:>10,d}   running-bound = {loss_sum/token_cnt:.4f}")

    return loss_sum / token_cnt

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=3, help="Sequence Length")
    parser.add_argument("--V", type=int, default=3, help="Vocabulary Size")
    parser.add_argument("--n_samples", type=int, default=1_000_000, help="Number of MC samples")
    args = parser.parse_args()

    gt_probs = md4_network.get_ground_truth_probs(args.L, args.V)
    lookup = md4_network.get_or_train_lookup(args.L, args.V)

    b = bound(args.L, args.V, lookup, gt_probs, n_samples=args.n_samples)
    
    true_entropy = -gt_probs @ np.log(np.maximum(gt_probs, 1e-12))
    print(f"\nTheoretical Minimum (True Sequence Entropy): {true_entropy:.4f}")
    print(f"Final Estimated Sequence Bound: {b:.4f}")