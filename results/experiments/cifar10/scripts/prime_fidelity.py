"""Login-node one-off: download Inception weights and CIFAR-10 train stats into the torch_fidelity cache."""
import sys
import torch_fidelity

m = torch_fidelity.calculate_metrics(input1='cifar10-val', input2='cifar10-train', fid=True, cuda=True, verbose=True, batch_size=256)
print(m)
