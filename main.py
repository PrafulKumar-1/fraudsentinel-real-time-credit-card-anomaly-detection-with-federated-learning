import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
import tensorflow_federated as tff
from collections import OrderedDict

# Simulate credit card transaction data
def generate_synthetic_data(num_samples=1000):
    np.random.seed(42)
    data = {
        'amount': np.random.rand(num_samples) * 100,
        'transaction_time': np.random.randint(0, 24, num_samples),
        'location_x': np.random.rand(num_samples),
        'location_y': np.random.rand(num_samples),
        'is_fraud': np.random.choice([0, 1], num_samples, p=[0.95, 0.05]) # 5% fraud rate
    }
    return pd.DataFrame(data)

# Preprocess data
def preprocess_data(df):
    X = df[['amount', 'transaction_time', 'location_x', 'location_y']]
    y = df['is_fraud']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, y_train, X_test, y_test

# Create a simple Keras model
def create_keras_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.Dense(16, activation='relu', input_shape=(4,)),
        tf.keras.layers.Dense(8, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    return model

def model_fn():
    keras_model = create_keras_model()
    return tff.learning.models.from_keras_model(
        keras_model,
        input_spec=tf.TensorSpec(shape=(None, 4), dtype=tf.float32),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.BinaryAccuracy()]
    )

# Simulate federated data
def create_federated_datasets(X_train, y_train, num_clients=3):
    client_ids = [f'client_{i}' for i in range(num_clients)]
    client_data = []

    # Split data among clients
    X_split = np.array_split(X_train, num_clients)
    y_split = np.array_split(y_train, num_clients)

    for i in range(num_clients):
        client_dataset = tf.data.Dataset.from_tensor_slices((X_split[i], y_split[i]))
        client_dataset = client_dataset.batch(32) # Batch size
        client_data.append(client_dataset)

    # Create a TFF ClientData object
    def dataset_fn(client_id):
        client_index = int(client_id.split('_')[1])
        return client_data[client_index]

    return client_ids, client_data

def train_federated_model(federated_dataset, iter = 5):
    # Federated Averaging algorithm
    iterative_process = tff.learning.algorithms.build_weighted_fed_avg(
        model_fn=model_fn,
        client_optimizer_fn=lambda: tf.keras.optimizers.Adam(learning_rate=0.01)
    )

    state = iterative_process.initialize()

    for round_num in range(iter):
        state, metrics = iterative_process.next(state, federated_dataset)
        print(f'Round {round_num + 1}, metrics={metrics}')

    return state

def evaluate_model(state, X_test, y_test):
    keras_model = create_keras_model()
    keras_model.compile(
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.BinaryAccuracy()]
    )

    # Extract weights from the trained federated model
    federated_weights = tff.learning.models.ModelWeights.from_model(model_fn().model, trainable_only=True)
    federated_weights.assign_weights_to(keras_model)

    # Evaluate on the test set
    loss, accuracy = keras_model.evaluate(X_test, y_test)
    print(f'Test Loss: {loss:.4f}')
    print(f'Test Accuracy: {accuracy:.4f}')

    # Make predictions
    y_pred = keras_model.predict(X_test)
    y_pred = (y_pred > 0.5).astype(int)  # Convert probabilities to binary predictions

    # Print classification report and confusion matrix
    print(classification_report(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))

if __name__ == '__main__':
    # Generate synthetic data
    df = generate_synthetic_data()

    # Preprocess data
    X_train, y_train, X_test, y_test = preprocess_data(df)

    # Create federated datasets
    client_ids, client_data = create_federated_datasets(X_train, y_train)

    # Convert client data to TFF format
    federated_train_data = [
        (client_id, client_dataset)
        for client_id, client_dataset in zip(client_ids, client_data)
    ]

    # Create a TFF simulation data source
    simulation_data = tff.simulation.datasets.TestClientData(federated_train_data)
    federated_dataset = simulation_data.create_tf_dataset_from_all_clients()

    # Train the federated model
    trained_state = train_federated_model(federated_dataset)

    # Evaluate the model
    evaluate_model(trained_state, X_test, y_test)