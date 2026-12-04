
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt


# How to Create Spectrograms in Python Using the Short-Time Fourier Transform

# We'll use Librosa and its STFT function to compute the Short-Time Fourier Transform.

file_path = "speech_01.wav"

audio_signal, sample_rate = librosa.load(file_path, sr=None)


# The audio_signal variable contains the audio samples, representing the signal's
# amplitude over time.
#
# Therefore, this is the time-domain representation that we'll transform
# into the frequency domain.

# The function breaks the audio signal into short, overlapping segments and applies
# the Fourier Transform to each segment, resulting in a complex-valued matrix
# stored in the variable S.

S = librosa.stft(audio_signal)

# Each value in S represents the magnitude and phase of a particular frequency
# component at a specific time.
#
# However, interpreting these raw complex numbers can be difficult.

# We need to convert the magnitude values in S into decibels to make
# the spectrogram easier to interpret.

# Decibels use a logarithmic scale, which allows us to represent a wide
# range of signal levels more clearly.
#
# This is useful because human perception of loudness is not linear
# with changes in sound amplitude.

# The abbreviation dB stands for decibels.

# The librosa.amplitude_to_db() function performs this conversion.

S_db = librosa.amplitude_to_db(abs(S), ref=np.max)


# First, the Short-Time Fourier Transform calculates the frequency components
# of the audio signal and stores them in S.
#
# The values in S are complex numbers that contain information about
# both magnitude and phase.
#
# Magnitude represents the strength of a frequency component.
#
# Phase represents its position within the oscillation cycle.
#
# Since we're interested in visualizing the magnitude, we use abs()
# to extract it from the complex values.

# The abs() function calculates the magnitude of each complex number,
# giving us the amplitude of each frequency component in the audio.

# These amplitude values can vary significantly and do not directly
# correspond to how humans perceive loudness.

# For example, an amplitude of 1000 does not necessarily sound
# ten times louder than an amplitude of 100.
#
# Therefore, we convert the amplitudes into decibels, making the
# differences in signal levels easier to visualize and analyze.

# The librosa.amplitude_to_db() function performs this conversion.

# The ref=np.max argument sets the maximum amplitude magnitude
# in the spectrogram as the reference level.

# print(np.max(S_db))  # 0.0

# Setting the reference level to the maximum magnitude normalizes
# the spectrogram so that its highest value is 0 dB.

# This means that the strongest frequency component in our spectrogram
# is represented by 0 dB, while weaker components have negative values.

# This makes it easier to understand the dynamic range by showing
# how much quieter other components are relative to the strongest one.

# This normalization is commonly used in audio analysis because it
# makes relative signal levels easier to interpret.


# Visualizing the Spectrogram

plt.figure(figsize=(12, 4))

# Using librosa.display.specshow() to display the spectrogram.
#
# The data argument receives S_db, which contains the spectrogram
# magnitude values converted into decibels.
#
# The sr argument specifies the sample rate of the audio signal.
#
# The x_axis="time" argument configures the horizontal axis
# to display time in seconds.
#
# The y_axis="log" argument configures the vertical axis
# to display frequencies using a logarithmic scale.
#
# A logarithmic frequency scale is commonly used when visualizing
# audio because it makes a wide range of frequencies easier to examine.

librosa.display.specshow(
    data=S_db,
    sr=sample_rate,
    x_axis="time",
    y_axis="log"
)

# plt.colorbar() adds a color bar to the plot, indicating the
# relative decibel levels represented by the spectrogram's colors.
#
# The format parameter displays the values without decimal places.

plt.colorbar(format="%+2.0f dB")

plt.title("Spectrogram")
plt.xlabel("Time")
plt.ylabel("Frequency")

plt.show()


# Understanding the Spectrogram

# The vertical axis on the left displays frequency in hertz (Hz).
#
# Lower frequencies appear near the bottom of the spectrogram,
# while higher frequencies appear toward the top.
#
# The maximum frequency displayed depends on the audio file's
# sample rate and the frequency range represented in the STFT.
#
# For example, an audio file sampled at 44,100 Hz has a Nyquist
# frequency of 22,050 Hz.

# The color bar on the right displays relative amplitude levels
# in decibels.
#
# The values typically range from approximately -80 dB to 0 dB
# when using Librosa's default top_db setting.
#
# Here, 0 dB represents the strongest frequency component
# in the spectrogram.
#
# A value of -80 dB represents a component that is much weaker
# than the reference level.
#
# With the default color map, brighter yellow tones represent
# stronger frequency components, while darker colors represent
# weaker components.

# Human speech typically has fundamental frequencies ranging
# from approximately 80 Hz to 250 Hz for many adult speakers,
# although the actual range varies between individuals.
#
# Speech also contains harmonics and other frequency components
# that can extend to 8,000 Hz or higher.

# Notice the yellowish tones between approximately 64 Hz and 256 Hz.
#
# These colors indicate that the frequency components in this range
# are relatively strong in the recording.
#
# This frequency range overlaps with the fundamental frequencies
# commonly found in human speech.
#
# Therefore, these components may be associated with the speaker's
# voice, although the frequency range alone does not prove that
# they represent speech rather than background noise.

# We can hear background noise in the audio file during quieter
# intervals when no speech is present.

# These regions may contain frequency components associated with
# background noise, even when their amplitudes are relatively low.

# Furthermore, the final one or two seconds of the audio recording
# appear to contain less background noise.
#
# Comparing this region with the rest of the spectrogram may help
# us identify frequency components associated with unwanted noise.

# In the original analysis, some of these components appeared
# in the range of approximately 512 Hz to 2,048 Hz and above.
#
# However, we should examine the spectrogram carefully before
# concluding that these frequencies are caused by background noise.

# We could attempt to reduce some of these unwanted frequency
# components and listen to the processed audio to determine
# whether the recording sounds clearer.

# However, we cannot simply remove every frequency component
# in these ranges because speech also contains energy at
# many of the same frequencies.
#
# Removing them entirely could damage the speech signal
# and make the recording harder to understand.

# Fortunately, we do not need to remove these frequencies manually.
#
# Python provides libraries and methods for reducing unwanted
# noise in audio recordings.
