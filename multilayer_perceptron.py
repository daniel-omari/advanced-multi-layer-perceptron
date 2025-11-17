import pickle
import numpy as np
import os
import matplotlib.pyplot as plt # For optional visualization

# Activations functions

def relu(x):
    """
    ReLU activation function.
    """
    return np.maximum(0, x)

def relu_derivative(x):
    """
    Derivative of the ReLU activation function.
    """
    return (x > 0).astype(np.float32)

def softmax(x):
    """
    Softmax activation function.
    Applies softmax to each row (sample) of the input.
    Ensures numerical stability by subtracting the max value from x.
    """
    # Subtract max for numerical stability
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

# Loss function

def cross_entropy_loss(y_true, y_pred):
    """
    Categorical Cross-Entropy Loss function.
    y_true: One-hot encoded true labels (N, num_classes)
    y_pred: Predicted probabilities from softmax (N, num_classes)
    """
    # Clip predictions to avoid log(0)
    y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
    loss = -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]
    return loss

def cross_entropy_loss_derivative(y_true, y_pred):
    """
    Derivative of Categorical Cross-Entropy Loss with respect to softmax inputs (logits).
    This derivative is combined with the softmax derivative for computational efficiency
    and numerical stability.
    y_true: One-hot encoded true labels (N, num_classes)
    y_pred: Predicted probabilities from softmax (N, num_classes)
    """
    return (y_pred - y_true) / y_true.shape[0] # divide by N for average gradient

# Loading functions

def load_cifar_batch(file_path):
    """
    Loads a single CIFAR-10 batch file.
    """
    with open(file_path, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

def load_cifar_dataset(data_dir):
    """
    Loads the entire CIFAR-10 dataset (training and test).
    """
    train_data = []
    train_labels = []

    # Load the training batches
    for i in range(1, 6):
        batch_path = os.path.join(data_dir, f'data_batch_{i}')
        batch_dict = load_cifar_batch(batch_path)
        train_data.append(batch_dict[b'data'])
        train_labels.extend(batch_dict[b'labels'])

    train_data = np.vstack(train_data)
    train_labels = np.array(train_labels)

    # Load test batch
    test_path = os.path.join(data_dir, 'test_batch')
    test_dict = load_cifar_batch(test_path)
    test_data = test_dict[b'data']
    test_labels = np.array(test_dict[b'labels'])

    # Load meta data to get class names
    meta_path = os.path.join(data_dir, 'batches.meta')
    meta_dict = load_cifar_batch(meta_path)
    class_names = [name.decode('utf-8') for name in meta_dict[b'label_names']]

    return train_data, train_labels, test_data, test_labels, class_names

def preprocess_data(images, labels, selected_class_names, all_class_names):
    """
    Filters images and labels for selected classes, normalizes, flattens,
    and one-hot encodes labels.
    """
    # Map class names to their original integer IDs
    selected_class_ids = [all_class_names.index(name) for name in selected_class_names]

    # Filter data for selected classes
    filtered_images = []
    filtered_labels_original_ids = []

    for i in range(len(labels)):
        if labels[i] in selected_class_ids:
            filtered_images.append(images[i])
            filtered_labels_original_ids.append(labels[i])

    filtered_images = np.array(filtered_images)
    filtered_labels_original_ids = np.array(filtered_labels_original_ids)

    # Map original filtered IDs to new sequential IDs (0 to N-1)
    original_id_to_new_id = {original_id: new_id for new_id, original_id in enumerate(selected_class_ids)}
    new_labels = np.array([original_id_to_new_id[original_id] for original_id in filtered_labels_original_ids])

    # Normalize images to [0, 1]
    normalized_images = filtered_images.astype(np.float32) / 255.0

    # One-hot encode labels
    num_classes = len(selected_class_names)
    one_hot_labels = np.zeros((len(new_labels), num_classes))
    for i, label_idx in enumerate(new_labels):
        one_hot_labels[i, label_idx] = 1

    return normalized_images, one_hot_labels, new_labels # Return new_labels for verification

class MLP:
    def __init__(self, layer_sizes):
        """
        Initializes the Multilayer Perceptron.

        Args:
            layer_sizes (list): A list of integers specifying the number of
                                 nodes in each layer, including input and output.
                                 Example: [input_dim, hidden1_dim, hidden2_dim, output_dim]
        """
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.weights = {} # dictionary holding weight matrices
        self.biases = {}  # dictionary holding bias vectors

        # Initialize weights and biases
        for i in range(self.num_layers - 1):
            input_dim = layer_sizes[i]
            output_dim = layer_sizes[i+1]

            # He Initialization (suitable for ReLU)
            self.weights[f'W{i+1}'] = np.random.randn(input_dim, output_dim) * np.sqrt(2. / input_dim)
            self.biases[f'b{i+1}'] = np.zeros((1, output_dim))

            print(f"Layer {i+1} (Input: {input_dim}, Output: {output_dim}):")
            print(f"  Weights W{i+1} shape: {self.weights[f'W{i+1}'].shape}")
            print(f"  Biases b{i+1} shape: {self.biases[f'b{i+1}'].shape}")

    def forward_pass(self, X):
        """
        Performs the forward pass through the network.

        Args:
            X (np.array): Input data (batch_size, input_dim).

        Returns:
            np.array: Predicted probabilities (batch_size, output_dim).
            dict: A dictionary storing activations and pre-activations (Z values)
                  for each layer, needed for backpropagation.
        """
        activations = {'A0': X}
        pre_activations = {}

        # Loop through hidden layers
        for i in range(1, self.num_layers - 1): # iterate up to the second to last layer (hidden layers)
            Z = activations[f'A{i-1}'] @ self.weights[f'W{i}'] + self.biases[f'b{i}']
            pre_activations[f'Z{i}'] = Z

            # Apply ReLU activation for hidden layers
            A = relu(Z)
            activations[f'A{i}'] = A

        # Calculate Z for output layer
        Z_out = activations[f'A{self.num_layers-2}'] @ self.weights[f'W{self.num_layers-1}'] + \
                self.biases[f'b{self.num_layers-1}']
        pre_activations[f'Z{self.num_layers-1}'] = Z_out

        # Apply Softmax activation for the output layer
        A_out = softmax(Z_out)
        activations[f'A{self.num_layers-1}'] = A_out # store final predictions as A_out

        return A_out, activations, pre_activations

    def backward_pass(self, X, Y_true, activations, pre_activations):
        """
        Performs the backward pass (backpropagation) to compute gradients.

        Args:
            X (np.array): Input data (batch_size, input_dim).
            Y_true (np.array): One-hot encoded true labels (batch_size, output_dim).
            activations (dict): Dictionary of activations (A values) from forward pass.
            pre_activations (dict): Dictionary of pre-activations (Z values) from forward pass.

        Returns:
            dict: A dictionary storing gradients for weights (dW) and biases (db).
        """
        grads = {}
        batch_size = X.shape[0]

        # Start backpropagation from the output layer
        dZ = cross_entropy_loss_derivative(Y_true, activations[f'A{self.num_layers-1}'])
        dZ = dZ * batch_size

        # Output Layer (last layer) gradients
        grads[f'dW{self.num_layers-1}'] = activations[f'A{self.num_layers-2}'].T @ dZ
        grads[f'db{self.num_layers-1}'] = np.sum(dZ, axis=0, keepdims=True)

        # Propagate error backwards to the previous layer's activations
        dA_prev = dZ @ self.weights[f'W{self.num_layers-1}'].T

        # Loop backwards through hidden layers
        for i in range(self.num_layers - 2, 0, -1): # from last hidden layer down to first hidden layer
            dZ = dA_prev * relu_derivative(pre_activations[f'Z{i}'])

            # Gradients for weights and biases of current layer
            grads[f'dW{i}'] = activations[f'A{i-1}'].T @ dZ
            grads[f'db{i}'] = np.sum(dZ, axis=0, keepdims=True)

            # Propagate error further backwards
            if i > 1: # if not the first hidden layer (input layer doesn't have gradients for its 'weights')
                dA_prev = dZ @ self.weights[f'W{i}'].T

        return grads

    def update_parameters(self, grads, learning_rate, batch_size):
        """
        Updates weights and biases using Stochastic Gradient Descent.

        Args:
            grads (dict): Dictionary of gradients (dW, db) from backward pass.
            learning_rate (float): The learning rate for parameter updates.
            batch_size (int): Number of samples in the current batch.
        """
        for i in range(1, self.num_layers):
            # dW and db were computed as sum of gradients over the batch so
            # we divide by batch_size to get the average gradient, then multiply by learning rate.
            self.weights[f'W{i}'] -= learning_rate * (grads[f'dW{i}'] / batch_size)
            self.biases[f'b{i}'] -= learning_rate * (grads[f'db{i}'] / batch_size)
    
    def evaluate(self, X, Y_true_one_hot):
        """
        Evaluates the model on given data, calculating loss and accuracy.

        Args:
            X (np.array): Input data (N, input_dim).
            Y_true_one_hot (np.array): One-hot encoded true labels (N, output_dim).

        Returns:
            tuple: (loss, accuracy)
        """
        predictions, _, _ = self.forward_pass(X)
        loss = cross_entropy_loss(Y_true_one_hot, predictions)

        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(Y_true_one_hot, axis=1)
        accuracy = np.mean(predicted_classes == true_classes)

        return loss, accuracy

    def train(self, X_train, Y_train_one_hot, X_val, Y_val_one_hot, epochs, batch_size, learning_rate):
        """
        Trains the MLP model.

        Args:
            X_train (np.array): Training images.
            Y_train_one_hot (np.array): One-hot encoded training labels.
            X_val (np.array): Validation images.
            Y_val_one_hot (np.array): One-hot encoded validation labels.
            epochs (int): Number of training epochs.
            batch_size (int): Size of mini-batches.
            learning_rate (float): Learning rate for the optimizer.

        Returns:
            dict: Training history (loss and accuracy for train and validation sets).
        """
        history = {
            'train_loss': [], 'train_accuracy': [],
            'val_loss': [], 'val_accuracy': []
        }
        num_train_samples = X_train.shape[0]

        print("\n--- Starting Training ---")
        for epoch in range(1, epochs + 1):
            # Shuffle training data
            permutation = np.random.permutation(num_train_samples)
            X_train_shuffled = X_train[permutation]
            Y_train_shuffled = Y_train_one_hot[permutation]

            epoch_train_losses = []
            epoch_train_accuracies = []

            for i in range(0, num_train_samples, batch_size):
                X_batch = X_train_shuffled[i:i + batch_size]
                Y_batch_one_hot = Y_train_shuffled[i:i + batch_size]

                # Ensure batch is not empty
                if X_batch.shape[0] == 0:
                    continue

                # Forward pass
                predictions, activations_cache, pre_activations_cache = self.forward_pass(X_batch)

                # Calculate loss and accuracy for the current batch
                batch_loss = cross_entropy_loss(Y_batch_one_hot, predictions)
                predicted_classes = np.argmax(predictions, axis=1)
                true_classes = np.argmax(Y_batch_one_hot, axis=1)
                batch_accuracy = np.mean(predicted_classes == true_classes)

                epoch_train_losses.append(batch_loss)
                epoch_train_accuracies.append(batch_accuracy)

                # Backward pass
                grads = self.backward_pass(X_batch, Y_batch_one_hot, activations_cache, pre_activations_cache)

                # Update parameters
                self.update_parameters(grads, learning_rate, X_batch.shape[0])

            # Calculate average training metrics for the epoch
            avg_train_loss = np.mean(epoch_train_losses)
            avg_train_accuracy = np.mean(epoch_train_accuracies)
            history['train_loss'].append(avg_train_loss)
            history['train_accuracy'].append(avg_train_accuracy)

            # Evaluate on validation set
            val_loss, val_accuracy = self.evaluate(X_val, Y_val_one_hot)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)

            print(f"Epoch {epoch}/{epochs}: "
                  f"Train Loss: {avg_train_loss:.4f}, Train Acc: {avg_train_accuracy:.4f} | "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}")

        print("--- Training Complete ---")
        return history

# Main execution block
if __name__ == "__main__":
    seed = 42
    np.random.seed(seed)
    
    data_dir = './cifar-10-batches-py'
    selected_class_names = ["airplane", "deer", "horse", "ship", "bird"]

    print("Loading full CIFAR-10 dataset...")
    train_data_full, train_labels_full, test_data_full, test_labels_full, all_class_names = \
        load_cifar_dataset(data_dir)
    print(f"Original CIFAR-10 class names: {all_class_names}")

    print(f"\nPreprocessing training data for selected classes: {selected_class_names}...")
    X_train_filtered, Y_train_one_hot_filtered, Y_train_int = preprocess_data(
        train_data_full, train_labels_full, selected_class_names, all_class_names
    )
    print(f"Shape of preprocessed training images (X_train_filtered): {X_train_filtered.shape}")
    print(f"Shape of one-hot encoded training labels (Y_train_one_hot_filtered): {Y_train_one_hot_filtered.shape}")

    print(f"\nPreprocessing test data for selected classes: {selected_class_names}...")
    X_test, Y_test_one_hot, Y_test_int = preprocess_data(
        test_data_full, test_labels_full, selected_class_names, all_class_names
    )
    print(f"Shape of preprocessed test images (X_test): {X_test.shape}")
    print(f"Shape of one-hot encoded test labels (Y_test_one_hot): {Y_test_one_hot.shape}")

    # Split training data into training and validation sets
    val_split_ratio = 0.2 # 20% for validation
    num_total_train = X_train_filtered.shape[0]
    num_val_samples = int(num_total_train * val_split_ratio)

    # Shuffle indices before splitting to ensure random distribution
    indices = np.arange(num_total_train)
    np.random.shuffle(indices)

    X_val = X_train_filtered[indices[:num_val_samples]]
    Y_val_one_hot = Y_train_one_hot_filtered[indices[:num_val_samples]]

    X_train = X_train_filtered[indices[num_val_samples:]]
    Y_train_one_hot = Y_train_one_hot_filtered[indices[num_val_samples:]]

    print(f"\nTraining data split: {X_train.shape[0]} samples for training, {X_val.shape[0]} samples for validation.")
    print(f"X_train shape: {X_train.shape}, Y_train_one_hot shape: {Y_train_one_hot.shape}")
    print(f"X_val shape: {X_val.shape}, Y_val_one_hot shape: {Y_val_one_hot.shape}")
    
    
    
    # Display a few images to verify
    print("\nDisplaying a few preprocessed images...")
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for i in range(5):
        img = X_train_filtered[i].reshape(3, 32, 32).transpose(1, 2, 0)
        axes[i].imshow(img)
        new_id_to_original_name = {new_id: name for new_id, name in enumerate(selected_class_names)}
        true_int_label = np.argmax(Y_train_one_hot_filtered[i])
        axes[i].set_title(new_id_to_original_name[true_int_label])
        axes[i].axis('off')
    plt.savefig('example_preprocessed_images.png')
    plt.close(fig)


    print("\nData loading and preprocessing complete!")

    # MLP Initialization
    print("\n--- MLP Initialization ---")
    input_dim = X_train.shape[1]
    output_dim = Y_train_one_hot.shape[1]
    
    # 3 hidden layers
    hidden_layer_1_nodes = 512
    hidden_layer_2_nodes = 256
    hidden_layer_3_nodes = 128
    
    mlp_architecture = [input_dim, hidden_layer_1_nodes, hidden_layer_2_nodes, hidden_layer_3_nodes, output_dim]
    print(f"MLP Architecture (nodes per layer): {mlp_architecture}")
    model = MLP(mlp_architecture)
    print("MLP model initialized successfully!")

    # Training Parameters
    epochs = 50 # testing with 50 (will probabbly need more)
    batch_size = 64
    learning_rate = 0.01
    
    # Train the model
    history = model.train(X_train, Y_train_one_hot, X_val, Y_val_one_hot,
                          epochs, batch_size, learning_rate)
    
    # Evaluate on Test Set after training
    print("\n--- Evaluating on Test Set ---")
    test_loss, test_accuracy = model.evaluate(X_test, Y_test_one_hot)
    print(f"Final Test Loss: {test_loss:.4f}")
    print(f"Final Test Accuracy: {test_accuracy:.4f}")

    # Plotting Results
    print("\n--- Plotting Training History ---")
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history['train_accuracy'], label='Train Accuracy')
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_history_plot.png')
    plt.close()

    print("Training history plot saved as 'training_history_plot.png'")
    print("Script finished successfully.")