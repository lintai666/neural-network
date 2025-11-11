import torch
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

if __name__ == "__main__":
# importing MNIST data from torchvision data
    training_data = datasets.MNIST(root="data", train=True, download=True, transform=ToTensor())

    test_data = datasets.MNIST(root="data", train=False, download=True, transform=ToTensor())
    
# taking 3 random images to test visualization and sampling
    figure = plt.figure(figsize=(9, 3))
    for i in range(1, 4):
        random_item = torch.randint(len(training_data), size = (1,)).item()
        img,label = training_data[random_item]
        ax = figure.add_subplot(1, 3, i)
        ax.set_title(label)
        ax.axis("off")
        ax.imshow(img.squeeze(), cmap="gray")
    plt.savefig("plots/mnist_samples.png")

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using {device} device")