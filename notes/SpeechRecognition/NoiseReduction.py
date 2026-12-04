
import librosa
import librosa.display
import soundfile as sf
import subprocess
import numpy as np
import matplotlib.pyplot as plt
import speech_recognition as sr

from jiwer import wer, cer


recognizer = sr.Recognizer()


def transcribe_audio(file_path):

    # Opening the audio file using the SpeechRecognition library.
    #
    # sr.AudioFile supports compatible audio formats, including
    # WAV, AIFF/AIFF-C, and FLAC.
    #
    # The source variable represents the opened audio source.

    with sr.AudioFile(file_path) as source:

        # The record() method reads the audio from the source.
        #
        # It returns an AudioData object containing the captured
        # audio samples and information needed for recognition.
        #
        # Unlike listening to a microphone, record() reads the
        # available audio data from the file.
        #
        # By default, it reads the entire file.

        audio_data = recognizer.record(source)

    # The audio source has now been closed.
    #
    # We can still use audio_data because the captured audio
    # is stored in memory.


    # Sending the Audio to Google Web Speech

    # recognize_google() sends the captured audio to Google's
    # web speech recognition service.
    #
    # Google's service analyzes the audio and attempts to
    # identify the spoken words.
    #
    # The recognized words are returned as a Python string.
    #
    # The language argument specifies the expected language.
    #
    # "en-US" indicates American English.
    #
    # This operation requires an internet connection and
    # a working recognition service.

    try:

        text = recognizer.recognize_google(
            audio_data,
            language="en-US"
        )

        return text

    except sr.UnknownValueError:

        # This exception occurs when the recognition service
        # cannot produce a transcription from the audio.

        print("Google Web Speech could not understand the audio.")

        return None

    except sr.RequestError as error:

        # This exception occurs when the recognition request
        # fails, such as when the service cannot be reached
        # or returns an error.

        print(f"Speech recognition request failed: {error}")

        return None


# ------------------------------------------------------------
# 1. Understanding Noise Reduction
# ------------------------------------------------------------

# Here, we'll demonstrate how to manually improve an audio file's clarity
# by reducing the relative strength of certain frequency components and
# emphasizing frequencies that may provide important information to the
# speech recognition model.

# In our previous session, we generated a spectrogram to analyze the audio
# file's frequencies, identify speech segments, and examine the frequency
# range of the background noise.

# Let's now see how to deal with this noise to improve our speech-to-text
# results.

# One approach to handling background noise and improving a speech
# recognition system's WER and CER results is to emphasize higher
# frequencies while reducing the relative impact of lower frequencies
# that may contain unwanted noise.

# High-frequency components of speech often carry essential information
# for understanding and differentiating words.

# These frequencies contain important speech details, such as information
# associated with consonants, that help distinguish between similar-sounding
# words.

# Emphasizing these higher frequencies may improve a speech recognition
# model's ability to accurately recognize speech, even in noisy environments.

# However, the effectiveness of this approach depends on the audio recording,
# the characteristics of the background noise, and the speech recognition
# model being used.


# ------------------------------------------------------------
# 2. Applying a Pre-Emphasis Filter
# ------------------------------------------------------------

# Librosa provides a straightforward solution for this task.

# The library allows us to apply a pre-emphasis filter to enhance higher
# frequency components relative to lower frequency components.

# This makes higher frequencies more prominent and may help the speech
# recognition system detect important speech details.

# This process can reduce the relative impact of lower-frequency noise,
# potentially improving the speech signal's clarity and transcription
# accuracy.

# However, pre-emphasis does not specifically distinguish between speech
# and noise. It can also emphasize unwanted high-frequency noise.

# Librosa offers a collection of audio processing effects that can enhance
# and manipulate audio signals in various ways.

# One function in this collection is preemphasis(), which is found in
# the librosa.effects module.

# It applies a filter that attenuates lower frequencies relative to
# higher frequencies in an audio signal.


file_path = "speech_01.wav"

audio_signal, sample_rate = librosa.load(file_path, sr=None)


# The function accepts the audio signal as its input, which in our case
# is stored in the audio_signal variable.

# The coef parameter determines the strength of the pre-emphasis filter.

# A higher coefficient, within the commonly used range of 0 to 1,
# produces stronger emphasis of higher frequencies relative to lower
# frequencies.

# The default coefficient in Librosa is 0.97.

# This is a commonly used value for emphasizing higher-frequency
# components in speech processing.

# However, the most suitable coefficient depends on the characteristics
# of the audio signal.

signal_filtered = librosa.effects.preemphasis(
    audio_signal,
    coef=0.97
)


# ------------------------------------------------------------
# 3. Saving the Filtered Audio File
# ------------------------------------------------------------

# Using the SoundFile library to save the processed audio signal
# as a WAV file.

# The sf.write() function accepts the output file path, the processed
# audio signal, and the sample rate.

output_file = "filtered_speech_01.wav"

sf.write(output_file, signal_filtered, sample_rate)


# ------------------------------------------------------------
# 4. Comparing the Original and Filtered Audio
# ------------------------------------------------------------

# Now that we have filtered our audio, we can compare the newly
# generated audio file with the original recording.

# Using the same method from earlier lessons, we can play both
# audio files using the afplay command on macOS.


# Play the original audio file.

# print("Playing original audio")
# subprocess.run(["afplay", file_path], check=True)


# Play the filtered audio file.

# print("Playing filtered audio")
# subprocess.run(["afplay", output_file], check=True)


# In this example, we can hear a reduction in some lower-frequency
# sounds and a clearer emphasis on higher frequencies.

# While the audio may not sound significantly better to us, the
# emphasized frequency components may provide useful information
# to the speech recognition model.


# ------------------------------------------------------------
# 5. Visualizing the Filtered Audio Spectrogram
# ------------------------------------------------------------

# Creating a spectrogram for the filtered version of the audio
# file so that we can compare it with the original version.

# This allows us to both hear and visualize the differences
# between the two recordings.

# Applying the Short-Time Fourier Transform (STFT) to the
# filtered audio signal.

Sb = librosa.stft(signal_filtered)

# Converting the magnitude values of the STFT into decibels.

S_dBb = librosa.amplitude_to_db(abs(Sb), ref=np.max)


# Plotting the spectrogram.

plt.figure(figsize=(12, 4))

librosa.display.specshow(
    data=S_dBb,
    sr=sample_rate,
    x_axis="time",
    y_axis="log"
)

plt.colorbar(format="%+2.0f dB")

plt.title("Spectrogram")
plt.xlabel("Time")
plt.ylabel("Frequency")

# plt.show()


# ------------------------------------------------------------
# 6. Understanding the Filtered Spectrogram
# ------------------------------------------------------------

# There is a noticeable difference between the two visualizations.

# In the filtered spectrogram, we can observe less intense yellow
# colors in certain regions, indicating weaker relative magnitudes
# for specific low- and mid-frequency components that appeared
# stronger in the original version.

# The speech segments, however, are still distinguishable, although
# some of their lower-frequency components appear darker.

# Focusing on the higher frequencies, we notice that some regions
# appear slightly more yellow than before.

# This is consistent with the expected behavior of the pre-emphasis
# filter, which emphasizes higher frequencies relative to lower
# frequencies.

# This may help the speech recognition model identify important
# speech details more accurately.

# Since each spectrogram uses its own maximum magnitude as the
# decibel reference, the colors represent relative signal levels
# rather than directly comparable absolute amplitudes.


# ------------------------------------------------------------
# 7. Transcribing the Filtered Audio
# ------------------------------------------------------------

# Transcribing the updated version of the audio file using the
# same transcription function from earlier.

transcribed_text_preemphasis = transcribe_audio(output_file)


# Example transcription generated by Google Web Speech:
#
# my name is Yvonne and I am excited to have you as part of our
# Learning Community before we get started I'd like to tell you
# a little bit about myself I'm a sound engineer term data scientist
# curious about machine learning and artificial intelligence my
# professional background is primarily in media production with
# a focus on audio it and Communications

# While Google's web speech recognition service may be adequate
# for basic transcription tasks, it may not provide the same
# level of contextual understanding or transcription accuracy
# as other, more advanced speech recognition models.

# Let's apply the WER and CER metrics to determine whether
# any improvements have been made.


# ------------------------------------------------------------
# 8. Defining the Ground Truth
# ------------------------------------------------------------

ground_truth = """My name is Ivan and I am excited to have you as part of our learning community!
Before we get started, I'd like to tell you a little bit about myself. I'm a sound engineer turned data scientist,
curious about machine learning and artificial intelligence. My professional background is primarily in media production,
with a focus on audio, IT, and communications"""


# ------------------------------------------------------------
# 9. Calculating WER and CER
# ------------------------------------------------------------

# We use the Jiwer library, which provides functions for
# calculating Word Error Rate (WER) and Character Error Rate (CER).
#
# Word Error Rate measures word-level errors in the transcription
# compared to the ground truth.
#
# The formula is:
#
# WER = (Substitutions + Deletions + Insertions)
#       / Number of words in the reference
#
# Character Error Rate uses the same approach but compares
# individual characters rather than complete words.
#
# Both metrics help us evaluate transcription accuracy.
#
# Lower WER and CER values generally indicate more accurate
# transcription results.
#
# We check whether transcription succeeded before calculating
# the error rates.


if transcribed_text_preemphasis is not None:

    # Displaying the transcription generated by Google Web Speech.

    print(transcribed_text_preemphasis)

    # Calculating Word Error Rate and Character Error Rate.

    calculated_wer = wer(
        ground_truth,
        transcribed_text_preemphasis
    )

    calculated_cer = cer(
        ground_truth,
        transcribed_text_preemphasis
    )

    # Displaying the calculated error rates.

    print(f"WER: {calculated_wer:.4f}")  # 0.2931
    print(f"CER: {calculated_cer:.4f}")  # 0.0748

else:

    # If the transcription failed, there is no text
    # available to compare against the ground truth.

    print("Transcription evaluation skipped because recognition failed.")


# ------------------------------------------------------------
# 10. Comparing the Evaluation Results
# ------------------------------------------------------------

# In this example, the filtered audio produced better results
# than the original audio recording.

# Original audio results:
#
# WER: 0.3390 (33.90%)
# CER: 0.0801 (8.01%)

# Filtered audio results:
#
# WER: 0.2931 (29.31%)
# CER: 0.0748 (7.48%)

# Both WER and CER decreased after applying the pre-emphasis
# filter, indicating improved transcription accuracy in this
# example.


# ------------------------------------------------------------
# 11. Additional Noise Reduction Methods
# ------------------------------------------------------------

# Various additional methods exist for processing audio files
# beyond the pre-emphasis function.

# For example, Librosa's trim() function, found in the
# librosa.effects module, can remove sections classified as
# silent or sufficiently quiet at the beginning and end of
# an audio signal.

# The trim() function does not specifically identify or remove
# background noise throughout an audio recording.

# The hpss() function, which stands for Harmonic-Percussive
# Source Separation, is also available in Librosa.

# This function separates the harmonic and percussive components
# of an audio signal.

# It may be useful for separating certain types of sounds,
# although it does not specifically isolate speech from
# background noise.

# Additionally, the adjust_for_ambient_noise() method from
# the SpeechRecognition library can adjust the recognizer's
# energy threshold based on ambient noise levels.

# This can help the recognizer distinguish speech activity
# from background sounds when listening to an audio source.

# However, this method does not directly filter noise from
# the audio signal itself.


# ------------------------------------------------------------
# 12. Limitations of Pre-Emphasis
# ------------------------------------------------------------

# Pre-emphasis is a valuable audio processing technique that
# may improve speech recognition results, but it is not the
# only solution.

# Additionally, some speech recognition models are trained
# using noisy audio recordings, allowing them to handle
# challenging audio files with minimal manual preprocessing.

# In our example, applying pre-emphasis improved the reported
# WER and CER results.

# However, issues such as missing punctuation and incorrectly
# recognized words remain.

# For example, the transcription contains "term" instead of
# "turned" in the phrase "sound engineer turned data scientist."

# Therefore, we'll introduce another speech-to-text method
# that uses a Transformer-based model and may produce more
# accurate transcriptions without requiring extensive manual
# noise reduction.