import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Define the base path for the training data directory
base_path = r"C:\Users\Ritesh\OneDrive\Desktop\WRAP WAKE\TrainingDATA"

# Define paths for audio and background sounds relative to the base path
audio_data_path = os.path.join(base_path, "audio_data")
background_sound_path = os.path.join(base_path, "background_sound")

# LOADING THE VOICE DATA FOR VISUALIZATION ###
walley_sample = os.path.join(background_sound_path, "0.wav")
data, sample_rate = librosa.load(walley_sample)

##### VISUALIZING WAVE FORM ##
plt.title("Wave Form")
librosa.display.waveplot(data, sr=sample_rate)
plt.show()

##### VISUALIZING MFCC #######
mfccs = librosa.feature.mfcc(y=data, sr=sample_rate, n_mfcc=40)
print("Shape of mfcc:", mfccs.shape)

plt.title("MFCC")
librosa.display.specshow(mfccs, sr=sample_rate, x_axis='time')
plt.show()

##### Doing this for every sample ##
all_data = []

# Define the directory paths for the classes
data_path_dict = {
    0: [os.path.join(background_sound_path, file_path) for file_path in os.listdir(background_sound_path)],
    1: [os.path.join(audio_data_path, file_path) for file_path in os.listdir(audio_data_path)]
}

# Process the audio files from both classes
for class_label, list_of_files in data_path_dict.items():
    for single_file in list_of_files:
        audio, sample_rate = librosa.load(single_file)  # Loading file
        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)  # Applying MFCC
        mfcc_processed = np.mean(mfcc.T, axis=0)  # Pre-processing (averaging MFCC over time)
        all_data.append([mfcc_processed, class_label])
    print(f"Info: Successfully Preprocessed Class Label {class_label}")

# Creating a DataFrame to store the features and labels
df = pd.DataFrame(all_data, columns=["feature", "class_label"])

###### SAVING FOR FUTURE USE ###
# Saving the DataFrame to a CSV or pickle file for future use
df.to_pickle(os.path.join(base_path, "final_audio_data_csv", "audio_data.pkl"))

