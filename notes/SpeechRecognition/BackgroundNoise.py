
import matplotlib.pyplot as plt
import subprocess
import librosa
import librosa.display


# Understanding Noise in Audio Files

# Spectrograms are incredibly useful tools in sound processing. They show how the frequency content
# of a signal changes over time, making it easier to identify noise, understand speech patterns,
# and analyze audio in detail.

# Spectrograms allow us to identify frequencies associated with unwanted noise, which can help
# us determine how to reduce the noise and improve the quality of our audio files.

# But what exactly is noise?

# Noise refers to any unwanted sound present in an audio recording that affects its clarity
# and quality. This includes sounds from the environment where the recording occurs,
# such as traffic, construction work, wind, birds, or people talking in the background.

# Other types of noise can include electrical noise from recording equipment, hum from
# power lines, or noise introduced during digital processing.

# As you've probably heard, our audio file contains significant background noise.

# Background noise can interfere with the audio content by masking important frequencies
# and making speech difficult to understand.

# Like humans, speech recognition systems can also have difficulty recognizing speech
# in noisy recordings. Many speech recognition tools incorporate techniques to handle noise
# and are trained using audio datasets that include noisy speech.

# However, noise in an audio file can still reduce transcription accuracy.

# So how can we handle noise in audio files manually?

# A good approach is to first visualize the audio signal and investigate its frequency content.
# We'll begin by examining the audio below to better understand where unwanted noise may occur.


file_path = "speech_01.wav"

audio_signal, sample_rate = librosa.load(file_path, sr=None)

plt.figure(figsize=(12, 4))
librosa.display.waveshow(audio_signal, sr=sample_rate)
plt.title("Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.tight_layout()
plt.show()

subprocess.run(["afplay", file_path], check=True)


# We can examine the waveform to observe changes in the amplitude of the audio signal.
# However, amplitude alone does not tell us which frequencies are associated with noise.

# Furthermore, the last one or two seconds of the audio file contain the phrase
# "IT and communications," which appears to have less background noise.

# This is useful because it allows us to examine the signal in this region and compare
# its waveform with the rest of the audio recording.

# However, to identify which frequencies may need to be reduced, we must examine
# the audio signal's frequency content.

# We mention frequencies quite often, but here we can only see amplitude values, right?

# So how can we use this information to identify the dominant frequencies in the audio file?

# This is where the Short-Time Fourier Transform (STFT) comes into play.

# The Short-Time Fourier Transform allows us to analyze how the frequency content of
# an audio signal changes over time.

# It converts short sections of the audio signal from the time domain into frequency-domain
# representations, making it possible to examine the audio file's frequency components.

# This helps us identify frequency patterns associated with speech and unwanted noise,
# which can guide our efforts to reduce background noise.

# Many speech recognition models use frequency-based representations or learned audio
# features as part of their processing pipelines, so we usually do not need to perform
# the STFT manually when using a speech recognition service.

# However, we'll demonstrate how to use the STFT to visualize a spectrogram.

# Visualizing a spectrogram is an essential skill when working with audio data because
# it allows us to examine dominant frequencies and identify frequency patterns
# associated with unwanted noise.
