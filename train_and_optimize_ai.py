import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Conv2D, Flatten, concatenate, Dropout
import numpy as np
import os
import io

# --- Configuration ---
# Set seed for reproducibility during testing
np.random.seed(42)
tf.random.set_seed(42)

# Define input shapes for the model
TIME_STEPS = 10  # 10 seconds of data window
ACOUSTIC_FEATURES = 40  # Represents Mel-Frequency Cepstral Coefficients (MFCCs)
HR_FEATURES = 1  # Normalized Heart Rate Variability (HRV) or absolute HR

# Output classes: 0: Safe/False Alarm, 1: Loud Distress, 2: Silent Restraint
OUTPUT_CLASSES = 3 

# --- 1. Data Simulation (Customized for Fastrack HR + Acoustic Only) ---
def create_multi_modal_data(num_samples):
    # Acoustic data: (Samples, Time Steps, Features, Channels) for CNN
    acoustic_data = np.random.rand(num_samples, TIME_STEPS, ACOUSTIC_FEATURES, 1)
    # HR data: (Samples, Features)
    hr_data = np.random.rand(num_samples, HR_FEATURES)
    labels = []
    
    # Define simulation ranges (0=SAFE, 1=LOUD_DISTRESS, 2=SILENT_RESTRAINT)
    for i in range(num_samples):
        # Evenly distribute samples for a balanced training set
        scenario = i % OUTPUT_CLASSES
        labels.append(scenario)

        if scenario == 1:  # LOUD_DISTRESS (High HR, Chaotic Acoustic)
            # HR spike (high normalized value: 0.8-1.0)
            hr_data[i, 0] = np.random.uniform(0.8, 1.0)
            # Acoustic: High energy / high variance (scream signature)
            acoustic_data[i] = acoustic_data[i] * np.random.uniform(1.5, 2.5) 
            
        elif scenario == 2:  # SILENT_RESTRAINT (High HR, Muffled/Flat Acoustic)
            # HR spike (very high stress: 0.9-1.0)
            hr_data[i, 0] = np.random.uniform(0.9, 1.0)
            # Acoustic: Near silence/Muffled (low variance, low energy)
            acoustic_data[i] = acoustic_data[i] * np.random.uniform(0.1, 0.3)
            
        else:  # SAFE/FALSE ALARM (Exercise or Noise)
            # HR can be medium-high for exercise
            hr_data[i, 0] = np.random.uniform(0.4, 0.7)
            # Acoustic: Rhythmic/Speech pattern (medium energy)
            acoustic_data[i] = acoustic_data[i] * np.random.uniform(0.5, 1.5)
            
    return acoustic_data.astype(np.float32), hr_data.astype(np.float32), np.array(labels)


# --- 2. Model Architecture (HR + Acoustic Fusion) ---
def build_multi_modal_model():
    
    # 2.1 Acoustic Stream (CNN) - For Scream/Silence Detection
    # CNN is perfect for treating the spectrogram data like an image
    acoustic_input = Input(shape=(TIME_STEPS, ACOUSTIC_FEATURES, 1), name='acoustic_input')
    x_acoustic = Conv2D(16, (3, 3), activation='relu', padding='same')(acoustic_input)
    x_acoustic = Flatten()(x_acoustic)
    x_acoustic = Dense(32, activation='relu')(x_acoustic)
    
    # 2.2 Physiological Stream (FCN) - For Stress/HR Spike Confirmation
    hr_input = Input(shape=(HR_FEATURES,), name='hr_input')
    x_hr = Dense(8, activation='relu')(hr_input)
    
    # 2.3 Fusion Layer
    # Combining the acoustic patterns and the stress level
    fused = concatenate([x_acoustic, x_hr])
    
    # Final Classification Layer
    x = Dense(32, activation='relu')(fused)
    x = Dropout(0.5)(x)
    output = Dense(OUTPUT_CLASSES, activation='softmax', name='output')(x)
    
    model = Model(inputs=[acoustic_input, hr_input], outputs=output)
    
    return model

# --- 3. Training and Optimization ---
def train_and_optimize():
    print("--- 1. Generating Simulated Data (Fastrack Focus: HR + Acoustic) ---")
    
    # Create training and test data
    NUM_SAMPLES = 12000
    acoustic_train, hr_train, labels_train = create_multi_modal_data(NUM_SAMPLES)
    acoustic_test, hr_test, labels_test = create_multi_modal_data(2000)

    print(f"Training data shape (Acoustic): {acoustic_train.shape}")
    print(f"Training data shape (HR): {hr_train.shape}")
    
    print("\n--- 2. Building and Training the Hybrid AI Model ---")
    model = build_multi_modal_model()
    model.compile(optimizer='adam', 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])
    
    # Train the model
    model.fit(
        {'acoustic_input': acoustic_train, 'hr_input': hr_train},
        labels_train,
        epochs=5,
        batch_size=32,
        validation_data=({'acoustic_input': acoustic_test, 'hr_input': hr_test}, labels_test),
        verbose=1
    )

    loss, acc = model.evaluate({'acoustic_input': acoustic_test, 'hr_input': hr_test}, labels_test, verbose=0)
    print(f"\nModel Trained Successfully. Test Accuracy: {acc*100:.2f}%")

    # --- 3. Optimization and TFLite Conversion ---
    TFLITE_MODEL_NAME = 'ai_safety_model.tflite'
    print(f"\n--- 3. Optimizing Model for Edge Deployment: {TFLITE_MODEL_NAME} ---")

    # The TFLite converter is required for model optimization
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Dynamic Range Quantization (Essential for Wearables)
    # Reduces model size and speeds up inference with minimal accuracy loss.
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # Convert the model
    tflite_model = converter.convert()

    print(f"\nOptimization complete. Model successfully converted to TFLite format.")
    print("This lightweight model is now ready to be integrated into the Kotlin/Java wearable app.")

    # NOTE: The resulting TFLite file data is returned for pipeline integration.
    return tflite_model

if __name__ == '__main__':
    # Execute the training pipeline
    tflite_model_data = train_and_optimize()
