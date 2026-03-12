import threading
import time
import sounddevice as sd
import librosa
import numpy as np
from tensorflow.keras.models import load_model
import pyttsx3

#### SETTING UP TEXT TO SPEECH ###
engine = pyttsx3.init()
voices = engine.getProperty('voices')
engine.setProperty('voice', 'HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens\TTS_MS_EN-US_DAVID_11.0')

def speak(audio):
    engine.say(audio)
    engine.runAndWait()

##### CONSTANTS ################
fs = 22050  # Sampling rate
seconds = 2  # Recording time in seconds

model = load_model("D:/pritish/ChatBot/WakeWordDetection/saved_model/WWD2.h5")

##### LISTENING THREAD #########
def listener():
    while True:
        # Record audio in a non-blocking way
        myrecording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='float32')
        sd.wait()  # Wait for recording to finish
        mfcc = librosa.feature.mfcc(y=myrecording.ravel(), sr=fs, n_mfcc=40)
        mfcc_processed = np.mean(mfcc.T, axis=0)
        
        # Pass the processed MFCC features for prediction
        prediction_thread(mfcc_processed)
        
        time.sleep(0.001)  # Small delay to prevent high CPU usage

def voice_thread():
    listen_thread = threading.Thread(target=listener, name="ListeningFunction")
    listen_thread.daemon = True  # Allow the thread to exit when the main program exits
    listen_thread.start()

##### PREDICTION THREAD #############
def prediction(y):
    prediction = model.predict(np.expand_dims(y, axis=0))  # Predict the class for the MFCC features
    
    if prediction[:, 1] > 0.96:  # If the model detects the wake word with high confidence
        print("Wake word detected with confidence:", prediction[:, 1])
        
        # Avoid multiple speech outputs by ensuring the speech function runs in its own thread
        if not engine._inLoop:
            speak("Hello, What can I do for you?")  # Respond with a text-to-speech message

    time.sleep(0.1)

def prediction_thread(y):
    pred_thread = threading.Thread(target=prediction, name="PredictFunction", args=(y,))
    pred_thread.start()

# Start the voice thread to listen and predict in parallel
voice_thread()

# Keep the main program running so the threads can work
try:
    while True:
        time.sleep(1)  # Main thread does nothing, just keeps the program running
except KeyboardInterrupt:
    print("Program terminated.")
