import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Activation, Dropout
from sklearn.metrics import confusion_matrix, classification_report
from plot_cm import plot_confusion_matrix

##### Loading saved pickle file ##############
base_path = r"C:\Users\Ritesh\OneDrive\Desktop\WRAP WAKE\TrainingDATA"
df = pd.read_pickle(os.path.join(base_path, "final_audio_data_csv", "audio_data.pkl"))

####### Making our data training-ready
X = df["feature"].values
X = np.concatenate(X, axis=0).reshape(len(X), 40)

y = np.array(df["class_label"].tolist())
y = to_categorical(y)

####### Train-test split ############
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

##### Training ############
model = Sequential([
    Dense(256, input_shape=X_train[0].shape),
    Activation('relu'),
    Dropout(0.5),
    Dense(256),
    Activation('relu'),
    Dropout(0.5),
    Dense(2, activation='softmax')
])

print(model.summary())

model.compile(
    loss="categorical_crossentropy",
    optimizer='adam',
    metrics=['accuracy']
)

print("Model Training...")

# Fit the model with the training data
history = model.fit(X_train, y_train, epochs=1000, batch_size=32, validation_data=(X_test, y_test))

# Save the model after training
model.save(os.path.join(base_path, "saved_model", "WWD.h5"))

# Evaluate the model performance
score = model.evaluate(X_test, y_test)
print(f"Test Loss: {score[0]}, Test Accuracy: {score[1]}")

#### Evaluating our model ###########
print("Model Classification Report: \n")
y_pred = np.argmax(model.predict(X_test), axis=1)
cm = confusion_matrix(np.argmax(y_test, axis=1), y_pred)
print(classification_report(np.argmax(y_test, axis=1), y_pred))

# Plot confusion matrix
plot_confusion_matrix(cm, classes=["Does not have Wake Word", "Has Wake Word"])
