
import numpy as np
import itertools
import argparse
import md4_network

def chain_run(L, V, steps, density, lookup):
    state = np.zeros(L, dtype=int)

    for step in steps:
        probs = lookup[tuple(state)]

        for idx in range(L):
            if state[idx] == 0:
                scale = (1.0 / density) / (1.0 - step)

                p_vocab = scale * probs[idx]       
                p0 = 1.0 - p_vocab.sum()           

                if p0 < 0:
                    p0 = 0.0
                
                prob_vec = np.concatenate(([p0], p_vocab))
                prob_vec /= prob_vec.sum()         

                state[idx] = np.random.choice(range(V + 1), p=prob_vec)

        if (state != 0).all():
            break

    return state

def counter(L, V, steps, density, lookup, gt_probs, n_runs=100_000):
    absorbing_states = list(itertools.product(range(1, V + 1), repeat=L))
    tally = {s: 0 for s in absorbing_states}

    print(f"Running Chain for L={L}, V={V} with {n_runs:,} iterations...\n")
    report_every = n_runs // 100 if n_runs >= 10 else 1

    for i in range(1, n_runs + 1):
        s = chain_run(L, V, steps, density, lookup)
        s_tuple = tuple(s)
        
        if s_tuple in tally:
            tally[s_tuple] += 1
        else:                       
            print("Unexpected absorbing state:", s_tuple)

        if i % report_every == 0:
            current_probs = np.array([tally[s] for s in absorbing_states]) / i
            safe_probs = np.maximum(current_probs, 1e-12) 
            
            current_ce = -gt_probs @ np.log(safe_probs)
            true_entropy = -gt_probs @ np.log(np.maximum(gt_probs, 1e-12))
            
            print(f"--- Step {i:,} / {n_runs:,} ---")
            print(f"Current Sequence CE: {current_ce:.4f}  (True Entropy ≈ {true_entropy:.4f})")
            print("Current Normalized Tally (Non-Zero States):")
            
            printed = 0
            for state_tuple, state_count in sorted(tally.items(), key=lambda x: -x[1]):
                if state_count > 0 and printed < 5:
                    print(f"  {state_tuple}: {state_count / i:.4f}")
                    printed += 1
            print("  ...\n")

    return tally

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=3, help="Sequence Length")
    parser.add_argument("--V", type=int, default=3, help="Vocabulary Size")
    parser.add_argument("--n_runs", type=int, default=100_000, help="Total chain iterations")
    parser.add_argument("--density", type=int, default=1000, help="Grid density for time steps")
    args = parser.parse_args()

    np.random.seed(0)  
    
    steps = np.linspace(0, 1, args.density, endpoint=False)
    
    gt_probs = md4_network.get_ground_truth_probs(args.L, args.V)
    lookup = md4_network.get_or_train_lookup(args.L, args.V)
    
    tally = counter(args.L, args.V, steps, args.density, lookup, gt_probs, n_runs=args.n_runs)
    
    print('-' * 40)
    print('FINAL SUMMARY')
    print('-' * 40)
    
    absorbing_states = list(itertools.product(range(1, args.V + 1), repeat=args.L))
    probs = np.array([tally[s] for s in absorbing_states]) / args.n_runs
    safe_probs = np.maximum(probs, 1e-12) 
    
    final_cross_entropy = -gt_probs @ np.log(safe_probs)
    true_entropy = -gt_probs @ np.log(np.maximum(gt_probs, 1e-12))
    
    print(f'Final Sequence Cross Entropy: {final_cross_entropy:.6f}')
    print(f'Theoretical Minimum (True Entropy): {true_entropy:.6f}')