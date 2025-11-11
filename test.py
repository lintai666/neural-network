from model import Neural_Network
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


if __name__ == "__main__":
    model2 = Neural_Network(
        input_size = 784,
        hidden1 = 512,
        hidden2 = 256,
        output = 10
        )

    # load saved weights
    model2.load()

    # download test dataset 
    transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.view(-1))
    ])

    test_dataset  = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # run and store predictions
    all_preds = []
    all_labels = []
    for imgs, labels in test_loader:
        output = model2.forward_pass(imgs)
        preds = torch.argmax(output, dim=1)
        all_preds.append(preds)
        all_labels.append(labels)
    label_predictions = torch.cat(all_preds)
    actual_labels = torch.cat(all_labels)

    # compute accuracy
    accuracy = (label_predictions == actual_labels).float().mean()
    print(f"Test Accuracy: {accuracy:.4f}")


    def visualize_mistakes():
        #takes a sample of the entries that the model got wrong
        got_wrong_mask = label_predictions != actual_labels
        got_wrong_indices = got_wrong_mask.nonzero(as_tuple=True)[0]
        sample_indices = got_wrong_indices[torch.randperm(len(got_wrong_indices))[:9]]

        figure = plt.figure(figsize=(9, 9))

        for i, idx in enumerate(sample_indices, 1):
            img, true_label = test_dataset[idx]
            machine_guess = label_predictions[idx].item()

            ax = figure.add_subplot(3, 3, i)
            ax.set_title(f"Pred: {machine_guess}, True: {true_label}")
            ax.axis("off")

            # reshape back to 28x28 since you flattened it
            ax.imshow(img.view(28, 28), cmap="gray")

        plt.tight_layout()
        plt.savefig("plots/sample_of_mistakes.png")
    
    visualize_mistakes()


