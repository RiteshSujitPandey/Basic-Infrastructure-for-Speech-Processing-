import os
import sounddevice as sd
from scipy.io.wavfile import write

# Define the base path for the training data directory
base_path = r"C:\Users\Ritesh\OneDrive\Desktop\WRAP WAKE\TrainingDATA"

# Define paths for audio and background sounds relative to the base path
audio_data_path = os.path.join(base_path, "audio_data")
background_sound_path = os.path.join(base_path, "background_sound")

# Ensure the directories exist before saving files
os.makedirs(audio_data_path, exist_ok=True)
os.makedirs(background_sound_path, exist_ok=True)

def record_audio_and_save(save_path, n_times=50):
    """
    This function will run `n_times` and every time you press Enter, you have to speak the wake word.

    Parameters
    ----------
    n_times: int, default=50
        The function will run n_times, default is set to 50.

    save_path: str
        Where to save the wav file generated in every iteration.
    """
    input("To start recording Wake Word press Enter: ")
    for i in range(n_times):
        fs = 44100  # Sampling frequency
        seconds = 2  # Duration of each recording in seconds

        # Record the audio
        myrecording = sd.rec(int(seconds * fs), samplerate=fs, channels=2)
        sd.wait()  # Wait until recording is done
        
        # Save the audio file to the specified path
        write(os.path.join(save_path, f"{i}.wav"), fs, myrecording)
        
        # Prompt to continue recording or stop
        input(f"Press Enter to record next or press ctrl + C to stop ({i + 1}/{n_times}): ")

def record_background_sound(save_path, n_times=50):
    """
    This function will run automatically `n_times` and record your background sounds so you can make some
    keyboard typing sound and say something gibberish.
    Note: You DON'T have to say the wake word this time.

    Parameters
    ----------
    n_times: int, default=50
        The function will run n_times, default is set to 50.

    save_path: str
        Where to save the wav file generated in every iteration.
        Note: Don't set it to the same directory where you have saved the wake word or it will overwrite the files.
    """
    input("To start recording your background sounds press Enter: ")
    for i in range(n_times):
        fs = 44100  # Sampling frequency
        seconds = 2  # Duration of each recording in seconds

        # Record the audio
        myrecording = sd.rec(int(seconds * fs), samplerate=fs, channels=2)
        sd.wait()  # Wait until recording is done
        
        # Save the audio file to the specified path
        write(os.path.join(save_path, f"{i}.wav"), fs, myrecording)
        
        # Print the current status
        print(f"Currently on {i+1}/{n_times}")

# Step 1: Record yourself saying the Wake Word
print("Recording the Wake Word:\n")
record_audio_and_save(audio_data_path, n_times=100) 

# Step 2: Record your background sounds (Just let it run, it will automatically record)
print("Recording the Background sounds:\n")
record_background_sound(background_sound_path, n_times=100)
