import torch

class Neural_Network:
    def __init__(self, input_size = 784, hidden1 = 128, hidden2 = 128, output = 10):
        # defining random weights and biases
        # input layer = 784 neurons (28x28), hidden1 = 128, hidden2 = 128, output = 10
        # we will implement gradient functions ourselves
        self.W1 = torch.randn(input_size, hidden1, requires_grad = False) * 0.1
        self.b1 = torch.zeros(hidden1, requires_grad = False)

        self.W2 = torch.randn(hidden1, hidden2, requires_grad = False) * 0.1
        self.b2 = torch.zeros(hidden2, requires_grad = False)

        self.W3 = torch.randn(hidden2, output, requires_grad = False) * 0.1
        self.b3 = torch.zeros(output, requires_grad = False)

        print(f"""Neural Network Initialized:
        input layer size: {input_size}
        hidden layer 1 size: {hidden1}
        hidden layer 2 size: {hidden2}
        output layer size: {output}
        """)

    def forward_pass(self, X):
        self.X = X
        # takes flattened input layer X, which has size (batch size, 784) and passes through two hidden layers for output of size (10,1)
        # using relu to transform outputs instead of sigmoid for hidden layers
        # apply sigmoid to final output

        #layer 1 using input layer
        layer1_output = X @ self.W1 + self.b1
        layer1_output = torch.relu(layer1_output)

        self.layer1_output = layer1_output
        
        #layer 2 using layer 1
        layer2_output = layer1_output @ self.W2 + self.b2
        layer2_output = torch.relu(layer2_output)

        self.layer2_output = layer2_output

        #output using layer 2
        final_output = layer2_output @ self.W3 + self.b3
        final_output = torch.sigmoid(final_output)

        self.final_output = final_output

        return final_output

    def backward_pass(self, expected, learning_rate = 0.01):
        # adjusts weights and biases after calculating gradient

        # 1) differentiating the loss function with regards to the output
        dLoss_dOutput = 2*(self.final_output - expected)/expected.size(0)
        # 2) applying the chain rule on the inner sigmoid function
        sigmoid_derivative = self.final_output*(1 - self.final_output)
        dL3 = dLoss_dOutput * sigmoid_derivative

        # calculate gradients wrt weights and biases
        dW3 = self.layer2_output.T @ dL3
        db3 = dL3.sum(0)

        # calculte desired change in activation of previous layer
        dA2 = dL3 @ self.W3.T

        # backprop through ReLU2, trivial derivative when using RELU function
        dL2 = dA2.clone()
        dL2[self.layer2_output <= 0] = 0
        
        dW2 = self.layer1_output.T @ dL2
        db2 = dL2.sum(0)
        dA1 = dL2 @ self.W2.T

        # backprop through ReLU1
        dL1 = dA1.clone()
        dL1[self.layer1_output <= 0] = 0

        dW1 = self.X.T @ dL1
        db1 = dL1.sum(0)

        # gradient descent update
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W3 -= learning_rate * dW3
        self.b3 -= learning_rate * db3

    def save(self, path='outputs/trained_nn.pth'):
        # saves the current model to a location
        torch.save({
            'W1': self.W1, 'b1': self.b1,
            'W2': self.W2, 'b2': self.b2,
            'W3': self.W3, 'b3': self.b3
        }, path)
    
    def load(self, path='outputs/trained_nn.pth'):
        # loads a saved model from a location
        checkpoint = torch.load(path, weights_only = True)
        self.W1 = checkpoint['W1']
        self.b1 = checkpoint['b1']
        self.W2 = checkpoint['W2']
        self.b2 = checkpoint['b2']
        self.W3 = checkpoint['W3']
        self.b3 = checkpoint['b3']


# a script to test using a random input
if __name__ == "__main__":
    model = Neural_Network()
    X = torch.randn(64, 784)
    print(len(model.forward_pass(X)))