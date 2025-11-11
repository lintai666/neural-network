import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import Neural_Network
import numpy as np

if __name__ == "__main__":
    
    # create one_hot helper that changes labels into comparable expected outputs
    def one_hot(labels, num_classes=10):
        return torch.nn.functional.one_hot(labels, num_classes=num_classes).float()\

    # compose transform that flattens input data into 784 vector
    transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.view(-1))
    ])

    # load data from datasets
    train_dataset = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    

    # change to dataLoaders
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)


    # start training with 784 -> 512 -> 256 -> 10 layout
    model = Neural_Network(
        input_size = 784,
        hidden1 = 512,
        hidden2 = 256,
        output = 10
        )
    epochs = 50
    print(f"epochs: {epochs}")
    lr = 0.05
    print(f"learning rate: {lr}")
    losses = []

    for epoch in range(epochs):
        epoch_loss = 0
        for input_batch, label_batch in train_loader:
            label_batch_oh = one_hot(label_batch)
            
            # forward pass
            output = model.forward_pass(input_batch)
            
            # compute loss
            loss = ((label_batch_oh - output)**2).mean()
            epoch_loss += loss.item() * input_batch.size(0)
            
            # backprop 
            model.backward_pass(expected = label_batch_oh, learning_rate = lr)


        # save loss to a list
        losses.append(epoch_loss/len(train_dataset))
        print(f"Epoch {epoch+1}, Loss: {epoch_loss/len(train_dataset):.6f}")
    

    # save final model
    model.save()
    print("model saved: CHECK DIRECTORY AND RENAME")
    # save epoch loss data
    np.save("outputs/epoch_loss.npy", losses)
    print("losses saved: CHECK DIRECTORY AND RENAME")


