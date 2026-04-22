"""
main.py
A complete script for the "Self-Pruning Neural Network" case study.
Trains a feed-forward network on CIFAR-10 that dynamically prunes its own connections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import math
import os

# --- Prunable Linear Layer ---
class PrunableLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # Gate scores tensor, same shape as weight tensor
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()
        
    def reset_parameters(self):
        # Standard Kaiming initialization for weights
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)
            
        # Initialize gate scores to 1.0 so gates start active
        nn.init.constant_(self.gate_scores, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

# --- Network Architecture ---
class SelfPruningMLP(nn.Module):
    def __init__(self):
        super(SelfPruningMLP, self).__init__()
        # Flattened CIFAR-10 input is 3 * 32 * 32 = 3072
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1) # Flatten image
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# --- Sparsity Regularization ---
def compute_sparsity_loss(model: nn.Module) -> torch.Tensor:
    """
    Computes the L1 norm of all post-sigmoid gate values.
    Since sigmoid forces values positive, this is essentially the sum of all gates.
    """
    sparsity_loss = torch.tensor(0.0, device=next(model.parameters()).device)
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            sparsity_loss += torch.sum(torch.abs(gates))
    return sparsity_loss

def calculate_sparsity_level(model: nn.Module, threshold: float = 1e-2) -> float:
    """
    Calculates the percentage of weights whose corresponding gate value is below `threshold`.
    """
    total_params = 0
    pruned_params = 0
    
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                pruned_params += torch.sum(gates < threshold).item()
                total_params += gates.numel()
                
    if total_params == 0:
        return 0.0
    return (pruned_params / total_params) * 100.0

# --- Training and Evaluation ---
def train_loop(model, device, train_loader, optimizer, lambda_val):
    model.train()
    running_loss = 0.0
    ce_loss_fn = nn.CrossEntropyLoss()
    
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        
        classification_loss = ce_loss_fn(output, target)
        sparsity_loss = compute_sparsity_loss(model)
        
        total_loss = classification_loss + (lambda_val * sparsity_loss)
        
        total_loss.backward()
        optimizer.step()
        
        running_loss += total_loss.item()
        
    return running_loss / len(train_loader)

def evaluate_model(model, device, test_loader):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
    accuracy = 100.0 * correct / total
    sparsity = calculate_sparsity_level(model)
    return accuracy, sparsity

def plot_gate_distribution(model, filename="gate_distribution.png"):
    """Saves a matplotlib plot showing the distribution of the final gate values."""
    model.eval()
    all_gates = []
    
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                # We want to view the post-sigmoid gate values
                gates = torch.sigmoid(module.gate_scores).cpu().numpy().flatten()
                all_gates.extend(gates.tolist())
                
    plt.figure(figsize=(9, 5))
    plt.hist(all_gates, bins=50, color='darkcyan', edgecolor='black', alpha=0.7)
    plt.title('Distribution of Final Gate Values')
    plt.xlabel('Post-Sigmoid Gate Value (0.0 to 1.0)')
    plt.ylabel('Frequency')
    plt.grid(axis='y', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"[*] Plotted final gate distribution to '{filename}'.")

# --- Main Execution Runner ---
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}\n")
    
    # Standard CIFAR-10 Data Loaders
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    os.makedirs('./data', exist_ok=True)
    
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=256, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=256, shuffle=False)
    
    lambdas_to_test = [0.0, 5e-5, 2e-4] 
    epochs = 5
    
    results = []
    best_model = None
    best_sparsity = -1.0
    
    for l_val in lambdas_to_test:
        print("-" * 50)
        print(f"Initiating Training | Lambda (Sparsity Target) = {l_val}")
        
        # Instantiate fresh model per test
        model = SelfPruningMLP().to(device)
        
        # We use a higher learning rate specifically for the gate scores 
        # so they can travel to negative values (prune) within just 5 epochs.
        gate_params = [p for n, p in model.named_parameters() if 'gate' in n]
        weight_params = [p for n, p in model.named_parameters() if 'gate' not in n]
        optimizer = optim.Adam([
            {'params': weight_params, 'lr': 0.001},
            {'params': gate_params, 'lr': 0.05}
        ])
        
        final_acc, final_spars = 0.0, 0.0
        
        for epoch in range(1, epochs + 1):
            avg_loss = train_loop(model, device, train_loader, optimizer, l_val)
            final_acc, final_spars = evaluate_model(model, device, test_loader)
            print(f"   Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Acc: {final_acc:.2f}% | Sparsity: {final_spars:.2f}%")
            
        results.append((l_val, final_acc, final_spars))
        
        if final_spars > best_sparsity and final_acc > 25.0:
            best_sparsity = final_spars
            best_model = model

    print("\n--- Final Network Results Summary ---")
    for res in results:
        print(f"Lambda: {res[0]:>6} | Test Accuracy: {res[1]:.2f}% | Sparsity Level: {res[2]:.2f}%")
        
    if best_model is not None:
        plot_gate_distribution(best_model, "gate_distribution.png")

if __name__ == '__main__':
    main()
