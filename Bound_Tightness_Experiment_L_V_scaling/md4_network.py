import os
import pickle
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def get_ground_truth_probs(L, V):
    """
    Creates a highly realistic ground truth distribution using a Bigram Model.
    This simulates realistic language/sequence data where adjacent tokens 
    are strongly correlated (grammar rules), and the overall distribution 
    has a natural Zipfian/heavy tail.
    """
    rng_state = np.random.get_state()
    np.random.seed(42) # Consistent seed for exact reproducibility

    # 1. Start distribution (skewed so some tokens are common starters)
    # A Dirichlet with alpha < 1 creates a sparse, spiky distribution.
    pi = np.random.dirichlet(np.full(V, 0.5))

    # 2. Transition matrix: T[i, j] = P(x_{t} = j | x_{t-1} = i)
    # Skewed so each token strongly prefers a specific next token (like real language)
    T = np.zeros((V, V))
    for i in range(V):
        T[i] = np.random.dirichlet(np.full(V, 0.2)) 

    # 3. Calculate exact probabilities for all sequences
    states = list(itertools.product(range(1, V + 1), repeat=L))
    probs = np.zeros(len(states))

    for idx, seq in enumerate(states):
        p = pi[seq[0] - 1]
        for t in range(1, L):
            p *= T[seq[t-1] - 1, seq[t] - 1]
        probs[idx] = p

    # Normalize (just for numerical safety)
    probs /= np.sum(probs)
    
    np.random.set_state(rng_state)
    return probs


class MD4_MLP(nn.Module):
    def __init__(self, L, V):
        super().__init__()
        self.L = L
        self.V = V
        # INTENTIONAL BOTTLENECK:
        # A tiny network (32 hidden units) cannot perfectly memorize the 
        # thousands of bigram sequence probabilities. It must learn the "grammar" 
        # rules, inevitably making structural approximation errors.
        self.net = nn.Sequential(
            nn.Linear(L * (V + 1), 3),
            nn.GELU(),
            nn.Linear(3, 3),
            nn.GELU(),
            nn.Linear(3, L * V)
        )

    def forward(self, x):
        # x shape: (B, L) with integers 0 to V
        B = x.shape[0]
        # One-hot encode the sequence including the mask token (id 0)
        x_one_hot = F.one_hot(x, num_classes=self.V + 1).float() 
        x_flat = x_one_hot.view(B, -1)
        
        logits = self.net(x_flat)
        logits = logits.view(B, self.L, self.V)
        return logits


def train_network(L, V, gt_probs, n_iters=4000, batch_size=512):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MD4_MLP(L, V).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    
    # Pre-compute all Ground Truth states for rapid sampling
    states = list(itertools.product(range(1, V + 1), repeat=L))
    states_tensor = torch.tensor(states, dtype=torch.long, device=device)
    gt_probs_tensor = torch.tensor(gt_probs, dtype=torch.float32, device=device)

    model.train()
    for i in range(n_iters):
        # 1. Sample GT sequences (x_0)
        idx = torch.multinomial(gt_probs_tensor, batch_size, replacement=True)
        x1 = states_tensor[idx] # (B, L)

        # 2. Sample time schedule t ~ U(0,1)
        t = torch.rand(batch_size, 1, device=device)

        # 3. Create MD4 Masking: token survives with probability t
        keep_prob = t.expand(-1, L)
        keep_mask = torch.rand(batch_size, L, device=device) < keep_prob
        
        xt = x1 * keep_mask.long() # masked tokens become 0
        is_masked = (xt == 0)

        # 4. Forward pass
        logits = model(xt) # (B, L, V)

        # 5. MD4 Continuous-Time Loss Formulation: 
        # L = E[ 1/(1-t) * CrossEntropy(x_masked) ]
        ce_loss = F.cross_entropy(logits.transpose(1, 2), x1 - 1, reduction='none') # (B, L)
        weight = 1.0 / (1.0 - t + 1e-5) # Importance weight
        
        loss = (ce_loss * is_masked.float() * weight).sum(dim=1).mean()

        # Optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i + 1) % 1000 == 0 or i == 0:
            print(f"  Train Step {i+1:4d} / {n_iters} | MD4 Loss: {loss.item():.4f}")

    return model.cpu()


def generate_lookup_from_network(L, V, model):
    """Evaluates the network on all possible states to build the lookup table."""
    model.eval()
    lookup = {}
    with torch.no_grad():
        for s in itertools.product(range(V + 1), repeat=L):
            if 0 not in s:
                lookup[s] = 'nothing'
                continue
            
            s_tensor = torch.tensor([s], dtype=torch.long)
            logits = model(s_tensor) # (1, L, V)
            probs = F.softmax(logits, dim=-1).squeeze(0).numpy() # (L, V)
            
            matrix =[]
            for i, val in enumerate(s):
                if val == 0:
                    matrix.append(probs[i])
                else:
                    # Token is unmasked, deterministic delta distribution
                    row = [0.0] * V
                    row[val - 1] = 1.0
                    matrix.append(row)
            lookup[s] = np.array(matrix)
            
    return lookup


def get_or_train_lookup(L, V, n_iters=4000):
    """Wrapper that caches the lookup table so the network is only trained once."""
    filename = f"md4_lookup_L{L}_V{V}.pkl"
    if os.path.exists(filename):
        print(f"Loading pre-trained MD4 network lookup from {filename}...")
        with open(filename, 'rb') as f:
            return pickle.load(f)
    
    print(f"Training MD4 PyTorch network for L={L}, V={V}...")
    gt_probs = get_ground_truth_probs(L, V)
    model = train_network(L, V, gt_probs, n_iters)
    lookup = generate_lookup_from_network(L, V, model)
    
    with open(filename, 'wb') as f:
        pickle.dump(lookup, f)
    print(f"Saved lookup table to {filename}.\n")
    
    return lookup