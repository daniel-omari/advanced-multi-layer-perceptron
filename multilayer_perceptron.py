import pickle
import numpy as np
import math
import os
import matplotlib.pyplot as plt

# Extra libraries for auto-download of CIFAR-10 function
# For convinience and reproducibility
import urllib.request
import tarfile

# Data Augmentation functions

def random_horizontal_flip(images):
    """
    Applies random horizontal flips to a batch of images.
    Images should be in (N, C*H*W) format.
    """
    
    N = images.shape[0]
    reshaped_images = images.reshape(N, 3, 32, 32)

    flipped_images = np.copy(reshaped_images)
    for i in range(N):
        if np.random.rand() < 0.5: # 50% chance to flip
            # Flip each color channel horizontally
            flipped_images[i] = flipped_images[i, :, :, ::-1]

    return flipped_images.reshape(N, -1) # flatten back to original (N, C*H*W) format

def random_crop(images, pad_amount=4):
    """
    Applies random padding and then takes a random crop.
    Images should be in (N, C*H*W) format.
    """
    N, D = images.shape
    C, H, W = 3, 32, 32

    # Reshape to (N, H, W, C) for easier padding with numpy.pad
    reshaped_images = images.reshape(N, C, H, W).transpose(0, 2, 3, 1)

    padded_images = np.pad(reshaped_images,
                           ((0, 0), (pad_amount, pad_amount), (pad_amount, pad_amount), (0, 0)),
                           mode='reflect') # 'reflect' mode pads with reflection of the vector edge

    cropped_images = np.zeros_like(reshaped_images)
    for i in range(N):
        h_start = np.random.randint(0, 2 * pad_amount + 1) # random start for height
        w_start = np.random.randint(0, 2 * pad_amount + 1) # random start for width
        cropped_images[i] = padded_images[i, h_start : h_start + H, w_start : w_start + W, :]

    return cropped_images.transpose(0, 3, 1, 2).reshape(N, -1)

# Activations functions

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(np.float32)

def softmax(x):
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


# CIFAR-10 Download Helper
# Utility function to automatically download and extract the CIFAR-10 dataset if it's not found in the specified directory
def download_and_extract_cifar10(data_folder):
    """
    Downloads and extracts the CIFAR-10 dataset if it's not already present.
    """
    cifar10_url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    archive_name = os.path.join(data_folder, "cifar-10-python.tar.gz")
    extracted_folder_name = os.path.join(data_folder, "cifar-10-batches-py")

    # Check if the extracted data directory exists
    if os.path.exists(extracted_folder_name):
        print(f"CIFAR-10 data already extracted in '{extracted_folder_name}'. Skipping download.")
        return

    # Create data folder if it doesn't exist
    os.makedirs(data_folder, exist_ok=True)

    # Download the archive
    if not os.path.exists(archive_name):
        print(f"Downloading CIFAR-10 dataset from {cifar10_url}...")
        try:
            urllib.request.urlretrieve(cifar10_url, archive_name)
            print(f"Download complete. Saved to '{archive_name}'")
        except Exception as e:
            print(f"Error downloading CIFAR-10: {e}")
            print("Please ensure you have an active internet connection.")
            return
    else:
        print(f"CIFAR-10 archive already exists at '{archive_name}'. Skipping download.")

    # Extract the archive
    print(f"Extracting CIFAR-10 dataset to '{data_folder}'...")
    try:
        with tarfile.open(archive_name, "r:gz") as tar:
            tar.extractall(path=data_folder)
        print("Extraction complete.")
    except Exception as e:
        print(f"Error extracting CIFAR-10: {e}")
        print("Please ensure the downloaded file is not corrupted and try again.")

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

    return normalized_images, one_hot_labels, new_labels

# Batch Normalization Functions
def batchnorm_forward(Z, gamma, beta, running_mean, running_variance, epsilon, momentum=0.9, training=True):
    """
    Forward pass for Batch Normalization.
    Z: input to BN layer (pre-activation, output from linear layer)
    gamma, beta: learnable parameters
    running_mean, running_variance: for inference
    epsilon: small constant for numerical stability
    momentum: for updating running_mean/variance
    training: boolean, True for training mode, False for inference mode
    """
    if training:
        mean = np.mean(Z, axis=0, keepdims=True)
        variance = np.var(Z, axis=0, keepdims=True)

        Z_hat = (Z - mean) / np.sqrt(variance + epsilon)
        BN_output = gamma * Z_hat + beta

        # Update running statistics (for inference)
        running_mean = momentum * running_mean + (1 - momentum) * mean
        running_variance = momentum * running_variance + (1 - momentum) * variance

        # Cache values needed for backward pass
        cache = (Z, Z_hat, mean, variance, gamma, epsilon)
        return BN_output, running_mean, running_variance, cache
    else:
        # Running statistics for inference
        Z_hat = (Z - running_mean) / np.sqrt(running_variance + epsilon)
        BN_output = gamma * Z_hat + beta
        return BN_output, running_mean, running_variance, None

def batchnorm_backward(d_out, cache):
    Z, Z_hat, mean, variance, gamma, epsilon = cache
    N = Z.shape[0]
    
    d_beta = np.sum(d_out, axis=0, keepdims=True)
    d_gamma = np.sum(d_out * Z_hat, axis=0, keepdims=True)
    
    d_Z_hat = d_out * gamma
    
    std_inv = 1. / np.sqrt(variance + epsilon)
    
    # d_Z = N * d_Z_hat * std_inv - d_Z_hat * (Z - mean) * std_inv**3 * (Z - mean) - d_Z_hat * std_inv
    d_Z_denom = 1 / (N * np.sqrt(variance + epsilon))
    d_Z = (d_Z_hat - np.mean(d_Z_hat, axis=0, keepdims=True) - (Z - mean) * np.mean(d_Z_hat * (Z - mean), axis=0, keepdims=True) / (variance + epsilon)) * gamma * std_inv

    d_norm = d_Z_hat
    d_variance = np.sum(d_norm * (Z - mean), axis=0, keepdims=True) * -0.5 * (variance + epsilon)**(-1.5)
    d_mean = np.sum(d_norm * -std_inv, axis=0, keepdims=True) + d_variance * np.sum(-2 * (Z - mean), axis=0, keepdims=True) / N

    dZ = d_norm * std_inv + d_variance * 2 * (Z - mean) / N + d_mean / N
    
    return dZ, d_gamma, d_beta

# Dropout Functions
def dropout_forward(A, dropout_rate, training):
    """
    Forward pass for Dropout.
    A: input activations to dropout layer
    dropout_rate: probability of setting an activation to zero
    training: boolean, True for training mode, False for inference mode
    """
    if training:
        # Create a mask: True where neuron is kept, False where its dropped
        # (1 - dropout_rate) = the probability of neuron being kept.
        mask = (np.random.rand(*A.shape) > dropout_rate) / (1 - dropout_rate)
        # Apply mask and scale activations (inverted dropout)
        A_dropped = A * mask
        # Cache mask for backward pass
        cache = mask
        return A_dropped, cache
    else:
        return A, None # no cache needed for inference

def dropout_backward(d_out, cache):
    """
    Backward pass for Dropout.
    d_out: gradient flowing into dropout layer from subsequent layer
    cache: cached mask from forward pass
    """
    mask = cache
    # Apply same mask to the incoming gradient
    d_A = d_out * mask
    return d_A

class MLP:
    def __init__(self, layer_sizes):
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.weights = {} # dictionary holding weight matrices
        self.biases = {}  # dictionary holding bias vectors
        self.gamma = {} # learnable scaling for Batch Norm
        self.beta = {} # learnable shifting for Batch Norm
        self.running_mean = {} # for inference
        self.running_variance = {}
        self.dropout_rate = 0.5 # default dropout rate
        self.epsilon = 1e-5 # small constant for numerical stability
        self.weight_decay_lambda = 0.001 # weight Decay (L2 Regularization) lambda

        # Initialize weights and biases
        for i in range(self.num_layers - 1):
            input_dim = layer_sizes[i]
            output_dim = layer_sizes[i+1]

            # He Initialization for weights
            limit = np.sqrt(2 / input_dim)
            self.weights[f'W{i+1}'] = np.random.randn(input_dim, output_dim) * np.sqrt(2. / input_dim)
            self.biases[f'b{i+1}'] = np.zeros((1, output_dim))

            # Initialize Batch Normalization parameters for hidden layers
            if i < self.num_layers - 2: # apply BN to all hidden layers
                self.gamma[f'gamma{i+1}'] = np.ones((1, output_dim))
                self.beta[f'beta{i+1}'] = np.zeros((1, output_dim))

                # Running statistics for inference
                self.running_mean[f'mean{i+1}'] = np.zeros((1, output_dim))
                self.running_variance[f'var{i+1}'] = np.ones((1, output_dim))

            print(f"Layer {i+1} (Input: {input_dim}, Output: {output_dim}):")
            print(f"  Weights W{i+1} shape: {self.weights[f'W{i+1}'].shape}")
            print(f"  Biases b{i+1} shape: {self.biases[f'b{i+1}'].shape}")
            if i < self.num_layers - 2:
                print(f" Gamma gamma{i+1} shape: {self.gamma[f'gamma{i+1}'].shape}")
                print(f" Beta beta{i+1} shape: {self.beta[f'beta{i+1}'].shape}")

    def forward_pass(self, X, training=True):
        """
        Performs the forward pass through the network with Batch Norm and Dropout.

        Args:
            X (np.array): Input data (batch_size, input_dim).
            training (bool): If True, use training mode (e.g., for Batch Norm, Dropout).

        Returns:
            tuple: (predictions, activations_cache, pre_activations_cache, bn_caches, dropout_caches)
        """
        activations = {'A0': X} # A0 is the input layer's activation
        pre_activations = {} # Z values before activation
        bn_caches = {} # cache for Batch Norm backward pass
        dropout_caches = {} # cache for Dropout backward pass

        A = X
        for i in range(1, self.num_layers): # from first hidden layer to output layer
            W = self.weights[f'W{i}']
            b = self.biases[f'b{i}']

            Z = A @ W + b # linear transformation
            pre_activations[f'Z{i}'] = Z

            if i < self.num_layers - 1: # apply ReLU and BN for hidden layers
                # Apply Batch Normalisation if configured
                if f'gamma{i}' in self.gamma: # check if BN parameters exist for this layer
                    Z_bn, self.running_mean[f'mean{i}'], self.running_variance[f'var{i}'], bn_cache = \
                        batchnorm_forward(Z, self.gamma[f'gamma{i}'], self.beta[f'beta{i}'],
                                          self.running_mean[f'mean{i}'], self.running_variance[f'var{i}'],
                                          self.epsilon, training=training)
                    bn_caches[f'BN{i}'] = bn_cache
                    A = relu(Z_bn)
                else: # no Batch Norm, just ReLU
                    A = relu(Z)

                    # Apply Dropout to hidden layer activations
                    A, dropout_cache = dropout_forward(A, self.dropout_rate, training)
                    dropout_caches[f'D{i}'] = dropout_cache
            else: # output layer
                A = softmax(Z)
            
            activations[f'A{i}'] = A
        predictions = A # final output from the network

        return predictions, activations, pre_activations, bn_caches, dropout_caches


    def backward_pass(self, X, Y_true, activations, pre_activations, bn_caches, dropout_caches):
        """
        Performs the backward pass (backpropagation) to compute gradients.

        Args:
            X (np.array): Input data (batch_size, input_dim).
            Y_true (np.array): One-hot encoded true labels (batch_size, output_dim).
            activations (dict): Dictionary of activations (A values) from forward pass.
            pre_activations (dict): Dictionary of pre-activations (Z values) from forward pass.
            bn_caches (dict): Dictionary of Batch Normalization caches from forward pass.
            dropout_caches (dict): Dictionary of Dropout caches from forward pass.

        Returns:
            dict: A dictionary storing gradients for weights (dW), biases (db), gamma (d_gamma), and beta (d_beta).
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
            
            if f'D{i}' in dropout_caches:
                dA_prev = dropout_backward(dA_prev, dropout_caches[f'D{i}'])
            
            # Gradient through ReLU
            dZ_relu = dA_prev * relu_derivative(pre_activations[f'Z{i}'])

            # If Batch Normalization was applied to this layer, backpropagate through it
            if f'BN{i}' in bn_caches:
                dZ, d_gamma, d_beta = batchnorm_backward(dZ_relu, bn_caches[f'BN{i}'])
                grads[f'd_gamma{i}'] = d_gamma
                grads[f'd_beta{i}'] = d_beta
            else:
                dZ = dZ_relu # if no BN, dZ is just dZ_relu

            # Gradients for weights and biases of current layer
            grads[f'dW{i}'] = activations[f'A{i-1}'].T @ dZ
            grads[f'db{i}'] = np.sum(dZ, axis=0, keepdims=True)
            grads[f'dW{i}'] += (self.weight_decay_lambda / batch_size) * self.weights[f'W{i}']

            # Propagate error further backwards
            if i > 1: # if not the first hidden layer (input layer doesn't have gradients for its 'weights')
                dA_prev = dZ @ self.weights[f'W{i}'].T
            else:
                pass

        return grads

    def update_parameters(self, grads, learning_rate, batch_size):
        """
        Updates weights, biases, gamma, and beta using Stochastic Gradient Descent.

        Args:
            grads (dict): Dictionary of gradients (dW, db, d_gamma, d_beta).
            learning_rate (float): The learning rate.
            batch_size (int): Number of samples in the current batch.
        """
        for i in range(1, self.num_layers):
            # Update weights and biases, including L2 regularization term for weights
            self.weights[f'W{i}'] -= learning_rate * (grads[f'dW{i}'] / batch_size)
            self.biases[f'b{i}'] -= learning_rate * (grads[f'db{i}'] / batch_size)

            # Update Batch Norm parameters if they exist for this layer
            if f'gamma{i}' in self.gamma:
                self.gamma[f'gamma{i}'] -= learning_rate * (grads[f'd_gamma{i}'] / batch_size)
                self.beta[f'beta{i}'] -= learning_rate * (grads[f'd_beta{i}'] / batch_size)
    
    def evaluate(self, X, Y_true_one_hot):
        """
        Evaluates the model on given data, calculating loss and accuracy.
        Sets training=False for inference mode (e.g., uses running_mean/var for BN).

        Args:
            X (np.array): Input data (N, input_dim).
            Y_true_one_hot (np.array): One-hot encoded true labels (N, output_dim).

        Returns:
            tuple: (loss, accuracy)
        """
        # Call forward_pass in inference mode
        predictions, _, _, _, _ = self.forward_pass(X, training=False)
        loss = cross_entropy_loss(Y_true_one_hot, predictions)

        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(Y_true_one_hot, axis=1)
        accuracy = np.mean(predicted_classes == true_classes)

        return loss, accuracy

    def train(self, X_train, Y_train_one_hot, X_val, Y_val_one_hot, epochs, batch_size, learning_rate):
        """
        Trains the MLP model with Batch Norm and Dropout.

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

                # Apply Data Augmentation
                X_batch_augmented = random_horizontal_flip(X_batch)
                X_batch_augmented = random_crop(X_batch_augmented, pad_amount=4)

                X_batch = X_batch_augmented # use augmented batch for training

                # Forward pass
                predictions, activations_cache, pre_activations_cache, bn_caches, dropout_caches = \
                    self.forward_pass(X_batch, training=True)

                batch_loss = cross_entropy_loss(Y_batch_one_hot, predictions)

                l2_reg_loss = 0
                for j in range(1, self.num_layers): # sum over all weight matrices
                    l2_reg_loss += np.sum(np.square(self.weights[f'W{j}']))

                batch_loss += (self.weight_decay_lambda / (2 * X_batch.shape[0])) * l2_reg_loss

                # Calculate loss and accuracy for the current batch
                predicted_classes = np.argmax(predictions, axis=1)
                true_classes = np.argmax(Y_batch_one_hot, axis=1)
                batch_accuracy = np.mean(predicted_classes == true_classes)

                epoch_train_losses.append(batch_loss)
                epoch_train_accuracies.append(batch_accuracy)

                # Backward pass
                grads = self.backward_pass(X_batch, Y_batch_one_hot, activations_cache, pre_activations_cache, bn_caches, dropout_caches)

                # L2 regularization term for weight gradients (already added in update_parameters)
                # for j in range(1, self.num_layers):
                #     grads[f'dW{j}'] += (self.weight_decay_lambda / X_batch.shape[0]) * self.weights[f'W{j}']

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

    download_and_extract_cifar10('./') # calls download function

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
    print("\n--- Deep MLP Initialization ---")
    input_dim = X_train.shape[1]
    output_dim = Y_train_one_hot.shape[1]
    
    # Deep model architecture (10 layers, 1 input + 8 hidden layers + 1 output)
    # deep_mlp_architecture = [input_dim, 512, 512, 256, 256, 128, 128, 64, 64, output_dim] # too powerful for the data (overfitting)
    deep_mlp_architecture = [input_dim, 256, 256, 128, 128, 64, 64, 32, 32, output_dim]
    
    print(f"Deep MLP Architecture (nodes per layer): {deep_mlp_architecture}")
    model = MLP(deep_mlp_architecture)
    print("Deep MLP model initialized successfully!")

    # Training Parameters
    epochs = 100
    batch_size = 64
    learning_rate = 0.002
    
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
    plt.savefig('deep_model_training_history_plot.png')
    plt.close()

    print("Training history plot saved as 'training_history_plot.png'")
    print("Script finished successfully.")