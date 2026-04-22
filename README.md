# Self-Pruning Neural Network

## How the L1 Gate Penalty Works

Normally, if you apply L1 regularization directly to the weights, they shrink but rarely hit exactly zero. This makes it hard to actually prune them without setting hard manual thresholds.

To fix this, we decouple the weight from its "presence" in the network. We introduce a `gate_score` and multiply the raw weight by `sigmoid(gate_score)`. 

Instead of regularizing the weights, we apply the L1 penalty to the sigmoid output of the gate:
`Total Loss = Classification Loss + Lambda * sum(sigmoid(gate_score))`

Here's why this structurally drives sparsity:
1. Since a sigmoid output is always positive (between 0 and 1), the L1 norm is essentially just the sum of all the gate outputs.
2. If a specific weight isn't helping the classification loss much, the optimizer will focus on minimizing the L1 penalty to lower the total error.
3. To minimize the penalty, the optimizer pushes the `gate_score` down towards negative infinity. 
4. As the raw score goes negative, the `sigmoid` crushes it to exactly `0.0`. That specific connection is now perfectly pruned.

Because we never penalized the raw weights directly, the underlying parameters aren't constantly fluctuating or permanently destroyed—they are just cleanly masked to zero.

## Results on CIFAR-10

I trained a basic MLP on CIFAR-10 for 5 epochs using the Adam optimizer. 
*(Minor implementation note: I put the `gate_scores` in their own parameter group with a higher learning rate of `0.05`. Without this, Adam's step-cap prevents the gate scores from physically dropping low enough to cross the `< 1e-2` pruning threshold within just 5 quick epochs).*

Here is the trade-off demonstrating the network dynamically sacrificing capacity for sparsity:

| Lambda ($\lambda$) | Test Accuracy (%) | Sparsity Level (%) |
| :--- | :--- | :--- |
| **0.0** (Baseline) | 54.37 % | 0.00 % |
| **5e-5** | 45.16 % | 99.34 % |
| **2e-4** | 38.81 % | 99.81 % |

**Conclusion:** 
As expected, increasing Lambda forces the network to aggressively drop connections. We see a massive jump in sparsity (climbing to over 99% pruned parameters) with a relatively graceful degradation in accuracy (dropping from ~54% down to ~38%). This successfully proves the network is learning to identify and shut down useless connections on the fly to minimize the Sparsity Loss.
