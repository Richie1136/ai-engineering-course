
# Google Web Speech Recognition
#
# This lesson demonstrates how to:
# 1. Load an audio file using Librosa.
# 2. Understand and visualize its waveform.
# 3. Play the audio file.
# 4. Transcribe speech using the SpeechRecognition library.
# 5. Understand how Google's speech recognition service fits into the process.


# Importing the libraries needed for this lesson.

import librosa
import librosa.display
import matplotlib.pyplot as plt
import speech_recognition as sr
import subprocess



# ------------------------------------------------------------
# 1. Loading the Audio File
# ------------------------------------------------------------

# The librosa.load() function reads an audio file and returns two values:
#
# 1. audio_signal:
#    A NumPy array containing the audio samples, which represent
#    the signal's amplitude over time.
#
# 2. sample_rate:
#    An integer representing the number of audio samples
#    captured per second, measured in hertz (Hz).
#
# We assign these returned values to two variables.
#
# Passing sr=None preserves the original sample rate rather than
# resampling the audio to Librosa's default sample rate.
#
# Resampling may be necessary when working with machine learning
# models that require a particular sample rate or when standardizing
# audio files for consistent processing.
#
# For example, some models expect audio sampled at 16,000 Hz.

file_path = "speech_01.wav"

audio_signal, sample_rate = librosa.load(file_path, sr=None)

# Displaying the sample rate of the audio file.

print(f"Sample Rate: {sample_rate} Hz")

# If the output is 44100, the audio is sampled 44,100 times per second.
#
# 44,100 Hz (44.1 kHz) is the standard sample rate used for audio CDs.


# ------------------------------------------------------------
# 2. Visualizing the Audio Waveform
# ------------------------------------------------------------

# A waveform is a graphical representation of the audio signal's
# amplitude over time.
#
# The horizontal axis (X-axis) represents time in seconds.
#
# The vertical axis (Y-axis) represents the signal's amplitude.
#
# Larger absolute amplitude values generally indicate stronger
# instantaneous signal levels.
#
# Digital audio samples are often represented as floating-point
# values between -1 and 1.
#
# Positive and negative values represent opposite directions
# of the signal's variation around its zero reference level.
#
# They do not directly measure the movement of individual air
# molecules. The recorded signal is an electrical or digital
# representation of variations in sound pressure.


# Creating a figure for the waveform.

# Uncomment this section to visualize the audio.

# plt.figure(figsize=(12, 4))

# Using Librosa to display the waveform.
#
# The first argument contains the audio samples.
# The sr argument specifies the sample rate so that Librosa
# can display the correct time values along the X-axis.

# librosa.display.waveshow(audio_signal, sr=sample_rate)

# Adding a title and labels.

# plt.title("Audio Waveform")
# plt.xlabel("Time (seconds)")
# plt.ylabel("Amplitude")

# plt.tight_layout()
# plt.show()


# ------------------------------------------------------------
# 3. Understanding the Waveform
# ------------------------------------------------------------

# The waveform helps us investigate how the audio signal changes
# throughout the recording.
#
# Sections with larger amplitude variations often correspond to
# stronger sounds, such as someone speaking loudly.
#
# Sections with smaller amplitude variations may indicate quieter
# speech, pauses, or background noise.
#
# However, perceived loudness depends on more than instantaneous
# amplitude. Frequency content and the signal's behavior over time
# also affect how loud a sound seems.
#
# For example, if the waveform begins with small amplitude values
# and becomes larger after two seconds, this may indicate that
# speech begins or becomes stronger around that point.
#
# The waveform allows us to identify:
#
# - Approximate speech activity and pauses.
# - Changes in signal intensity.
# - Quiet and loud sections.
# - Possible clipping.
# - The recording's overall duration.


# ------------------------------------------------------------
# 4. Understanding Audio Clipping
# ------------------------------------------------------------

# Clipping occurs when the signal exceeds the maximum amplitude
# that an audio system can represent or reproduce.
#
# When this happens, the waveform may be truncated at its limits,
# introducing distortion.
#
# For example, a person speaking too loudly into a microphone
# may cause clipping if the recording gain is too high.
#
# In normalized floating-point audio, the nominal full-scale
# limits are commonly -1 and +1.
#
# A peak amplitude of 0.75 corresponds to 75% of full scale.
#
# This provides some headroom below the digital full-scale limit,
# but it does not guarantee that the recording is free of
# distortion or that its loudness is consistent.
#
# Clipping may already have occurred during recording, even if
# the stored audio samples are subsequently reduced in amplitude.


# ------------------------------------------------------------
# 5. Playing the Audio File
# ------------------------------------------------------------

# Before transcribing the audio, it is useful to listen to it.
#
# On macOS, the afplay command can play audio files.
#
# subprocess.run() executes the command.
#
# check=True raises an exception if the command exits
# with a nonzero status.
#
# This command is specific to macOS.

# Uncomment the following line to play the audio file.

# subprocess.run(["afplay", file_path], check=True)

# If the waveform window is open, close it after viewing the graph.
# When plt.show() blocks execution, the program continues after
# the graph window is closed.


# ------------------------------------------------------------
# 6. Introduction to Speech Recognition
# ------------------------------------------------------------

# Speech recognition converts spoken language into written text.
#
# The SpeechRecognition Python library provides a convenient
# interface for working with audio sources and speech-to-text
# recognition engines.
#
# Depending on the recognizer method, it can communicate with
# external speech recognition services or use supported local
# recognition backends.
#
# In this lesson, we use Google's web speech recognition service
# through the recognize_google() method.
#
# The library handles preparing the audio and communicating
# with the recognition service.
#
# Google's service performs the actual speech-to-text inference.


# ------------------------------------------------------------
# 7. Initializing the Recognizer
# ------------------------------------------------------------

# The Recognizer class provides methods for recording audio
# and requesting speech recognition.
#
# We create an instance of this class using sr.Recognizer().
#
# This recognizer will be used to:
#
# 1. Read audio from our WAV file.
# 2. Store the captured audio as an AudioData object.
# 3. Send the audio to Google's speech recognition service.
# 4. Receive the transcription as text.

recognizer = sr.Recognizer()


# ------------------------------------------------------------
# 8. Creating the Transcription Function
# ------------------------------------------------------------

# This function accepts the path to an audio file and attempts
# to convert the spoken words into written text.
#
# We use the Python with statement to manage the audio source.
#
# The with statement automatically closes the source when
# the block finishes, including when an exception occurs.
#
# This helps prevent unnecessary resource usage and avoids
# leaving file handles open.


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


    # --------------------------------------------------------
    # 9. Sending the Audio to Google Web Speech
    # --------------------------------------------------------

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
# 10. Transcribing the Audio File
# ------------------------------------------------------------

# Calling our function and passing the audio file path.
#
# The returned transcription is stored in transcribed_text.

transcribed_text = transcribe_audio(file_path)

# Displaying the recognized text if transcription succeeded.

if transcribed_text is not None:

    print("\nGoogle Web Speech Transcription:")
    print(transcribed_text)


# ------------------------------------------------------------
# 11. Understanding the Speech Recognition Process
# ------------------------------------------------------------

# When we call recognize_google(), the SpeechRecognition library
# prepares the audio and sends a recognition request to Google's
# service.
#
# The service processes the audio using speech recognition models
# and returns a transcription.
#
# In speech recognition systems generally, audio processing may
# involve several concepts covered in previous lessons:
#
# 1. Acoustic features:
#    Audio can be represented using frequency-based features,
#    such as spectrograms or other learned representations.
#
# 2. Acoustic modeling:
#    Models learn relationships between audio patterns and
#    linguistic information.
#
# 3. Language modeling:
#    Linguistic context can help a system select plausible
#    word sequences.
#
# 4. Neural networks:
#    Speech recognition architectures may use CNNs, RNNs,
#    Transformers, or other neural network structures.
#
# 5. Decoding:
#    The system produces a sequence of recognized words
#    from the processed audio.
#
# These are general speech recognition concepts.
#
# Google's exact internal architecture for the service accessed
# by recognize_google() is not fully documented publicly.
#
# Therefore, we should not assume that this specific service
# always uses a particular spectrogram, phoneme recognition
# stage, or neural network architecture.


# ------------------------------------------------------------
# 12. Understanding Transcription Limitations
# ------------------------------------------------------------

# Speech recognition results are not always perfectly accurate.
#
# Potential problems include:
#
# - Incorrectly recognized words.
# - Missing words.
# - Extra words.
# - Incorrect punctuation.
# - Difficulty recognizing accents or unfamiliar terminology.
# - Errors caused by background noise.
#
# Punctuation may be missing or inconsistent depending on
# the service and its output.
#
# However, missing punctuation alone does not establish
# that the recognized words are incorrect.
#
# To measure transcription accuracy, we can compare the
# recognized text against a verified reference transcription.
#
# Two commonly used evaluation metrics are:
#
# Word Error Rate (WER)
# Character Error Rate (CER)
#
# WER measures word-level substitutions, deletions, and insertions
# relative to the number of words in the reference transcript.
#
# CER performs a similar calculation at the character level.
#
# Lower error rates generally indicate better transcription
# accuracy.
#
# We can calculate these metrics using the jiwer library
# in a later lesson once we have a reference transcription.


# ------------------------------------------------------------
# 13. Key Takeaways
# ------------------------------------------------------------

# 1. Librosa can load and analyze digital audio signals.
#
# 2. Waveforms help us visualize changes in audio amplitude
#    over time.
#
# 3. SpeechRecognition provides a Python interface for reading
#    audio and interacting with recognition engines.
#
# 4. sr.Recognizer() creates the recognizer object.
#
# 5. sr.AudioFile() opens a supported audio file.
#
# 6. recognizer.record() captures audio into an AudioData object.
#
# 7. recognizer.recognize_google() requests transcription from
#    Google's web speech recognition service.
#
# 8. UnknownValueError and RequestError help us handle common
#    speech recognition failures.
#
# 9. WER and CER can be used to evaluate transcription accuracy
#    when a reference transcript is available.
#
# 10. The SpeechRecognition library is an interface; Google's
#     service performs the actual recognition for this method.
