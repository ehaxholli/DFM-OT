
import torch

# Load the tensor from a file
tensor = torch.load('char_percentages.pth')

# Print the loaded tensor
print(1-((1-tensor)*tensor).sum())