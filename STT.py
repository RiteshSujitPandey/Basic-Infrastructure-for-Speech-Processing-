import threading
import time
import sounddevice as sd
import PyAudio as PA
import librosa
import numpy as np
import pyttsx3
import speech_recognition as sr  # Importing the speech recognition library
from tensorflow.keras.models import load_model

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
            # After responding, start listening for a command to transcribe
            transcribe_and_send_to_deepseek()

    time.sleep(0.1)

def prediction_thread(y):
    pred_thread = threading.Thread(target=prediction, name="PredictFunction", args=(y,))
    pred_thread.start()

##### SPEECH TO TEXT FUNCTION #########
def transcribe_and_send_to_deepseek():
    recognizer = sr.Recognizer()  # Initialize recognizer from speech_recognition library
    with sr.Microphone() as source:
        print("Listening for command...")
        recognizer.adjust_for_ambient_noise(source)  # Adjust for ambient noise
        audio = recognizer.listen(source)  # Capture the audio

        try:
            print("Transcribing speech...")
            text = recognizer.recognize_google(audio)  # Google Web Speech API for transcription
            print(f"Transcribed Text: {text}")

            # Send the transcribed text to DeepSeek (here we assume you have DeepSeek's processing ready)
            # Replace this with your DeepSeek function call
            send_to_deepseek(text)  # Assuming `send_to_deepseek` is a function that sends text to DeepSeek

        except sr.UnknownValueError:
            print("Could not understand the audio.")
            speak("Sorry, I didn't catch that. Could you please repeat?")
        except sr.RequestError as e:
            print(f"Could not request results from Google Speech Recognition service; {e}")
            speak("Sorry, I'm having trouble processing your speech right now.")

##### FUNCTION TO SEND TEXT TO DEEPSEEK ##########
def send_to_deepseek(text):
    # Assuming DeepSeek is set up for text input, you would send the text here.
    # This is just a placeholder function to demonstrate how the text would be sent.
    print(f"Sending text to DeepSeek: {text}")
    # Call your DeepSeek model or API here for processing the text
    # For example: deepseek_model.process_text(text)
    # deepseek_response = deepseek_model.process_text(text)
    # print(deepseek_response)

# Start the voice thread to listen and predict in parallel
voice_thread()

# Keep the main program running so the threads can work
try:
    while True:
        time.sleep(1)  # Main thread does nothing, just keeps the program running
except KeyboardInterrupt:
    print("Program terminated.")
