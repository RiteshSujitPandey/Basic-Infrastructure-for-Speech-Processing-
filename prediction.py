####### IMPORTS ##########

import sounddevice as sd
from scipy.io.wavfile import write
import librosa
import numpy as np
from tensorflow.keras.models import load_model

####### ALL CONSTANTS #####
fs = 44100  # Sampling rate
seconds = 2  # Length of each recording in seconds
filename = "prediction.wav"  # Temporary filename to save the recording
class_names = ["Wake Word NOT Detected", "Wake Word Detected"]  # Class names for prediction output

##### LOADING OUR SAVED MODEL and PREDICTING ###
model = load_model("saved_model/WWD2.h5")  # Load the trained model (make sure the path is correct)

print("Prediction Started: ")

i = 0
while True:
    print("Say Now: ")
    
    # Record the audio
    myrecording = sd.rec(int(seconds * fs), samplerate=fs, channels=2)
    sd.wait()  # Wait for the recording to finish
    
    # Save the recorded audio
    write(filename, fs, myrecording)
    
    # Load and preprocess the audio
    audio, sample_rate = librosa.load(filename)
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mfcc_processed = np.mean(mfcc.T, axis=0)  # Average over time to reduce dimensions
    
    # Make the prediction
    prediction = model.predict(np.expand_dims(mfcc_processed, axis=0))  # Expand dims for model input
    
    # Check if the model predicts the wake word
    if prediction[:, 1] > 0.99:
        print(f"Wake Word Detected for ({i})")
        print("Confidence:", prediction[:, 1])
        i += 1
    else:
        print(f"Wake Word NOT Detected")
        print("Confidence:", prediction[:, 0])
