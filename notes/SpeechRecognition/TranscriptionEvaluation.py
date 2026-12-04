
# Transcription Evaluation
#
# This lesson demonstrates how to:
# 1. Load an audio file using Librosa.
# 2. Understand and visualize its waveform.
# 3. Play the audio file.
# 4. Transcribe speech using the SpeechRecognition library.
# 5. Evaluate transcription accuracy using WER and CER.


# Importing the libraries needed for this lesson.

import librosa
import librosa.display
import matplotlib.pyplot as plt
import speech_recognition as sr
import subprocess

from jiwer import wer, cer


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

# print(f"Sample Rate: {sample_rate} Hz")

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

# Adding a title and labels to the plot.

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


# ------------------------------------------------------------
# 11. Evaluating Transcription Accuracy
# ------------------------------------------------------------

# We will use WER and CER to evaluate the quality of our
# transcription.
#
# To evaluate a transcription using WER and CER, we first need
# a reference transcription, often called the ground truth.
#
# The ground truth is an accurate, manually verified
# transcription of the audio content that serves as
# the standard for comparison.
#
# In other words, the ground truth is the accurate text
# against which the generated transcription is assessed.
#
# It provides a benchmark for measuring the accuracy
# of the speech recognition system.
#
# WER and CER are calculated by comparing the errors
# in the generated transcription against the ground truth.


ground_truth = """My name is Ivan and I am excited to have you as part of our learning community!
Before we get started, I'd like to tell you a little bit about myself. I'm a sound engineer turned data scientist,
curious about machine learning and artificial intelligence. My professional background is primarily in media production,
with a focus on audio, IT, and communications"""


# ------------------------------------------------------------
# 12. Calculating WER and CER
# ------------------------------------------------------------

# We use the Jiwer library, which provides functions for
# calculating Word Error Rate (WER) and Character Error Rate (CER).
#
# Word Error Rate measures the number of word-level errors
# in the transcription compared to the ground truth.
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


if transcribed_text is not None:

    # Displaying the transcription generated by Google Web Speech.

    print(transcribed_text)

    # Calculating Word Error Rate and Character Error Rate.

    calculated_wer = wer(ground_truth, transcribed_text)
    calculated_cer = cer(ground_truth, transcribed_text)

    # Displaying the calculated error rates.

    print(f"WER: {calculated_wer:.4f}")
    print(f"CER: {calculated_cer:.4f}")

else:

    # If the transcription failed, there is no text
    # available to compare against the ground truth.

    print("Transcription evaluation skipped because recognition failed.")


# ------------------------------------------------------------
# 13. Understanding the WER Results
# ------------------------------------------------------------

# In the original lesson, the reported Word Error Rate
# was 0.3390, equivalent to 33.90%.
#
# This means that the total number of word-level errors,
# including substitutions, deletions, and insertions,
# was approximately 33.90% of the number of reference words.
#
# The transcription contained several substitution errors
# involving misrecognized words.
#
# For example, the original lesson identified the name
# "Ivan" as being transcribed as "Yvonne".
#
# If "Ivan" is the correct spoken name, this would represent
# a substitution error.
#
# The actual name should be verified by listening to the audio.
#
# We also observed that "artificial intelligence" was
# capitalized in the ground truth but not in the transcription.
#
# Capitalization differences can affect WER when text is
# compared without normalization.
#
# The same applies to punctuation attached to words.
#
# These differences may not change the meaning of a sentence,
# but they can still affect the calculated error rate.
#
# Other substitutions may change the meaning of a sentence
# or produce an interpretation that does not make sense.
#
# Overall, these errors can significantly affect WER,
# particularly in shorter transcriptions where each
# word contributes more heavily to the final result.
#
# This emphasizes the importance of using accurate,
# context-appropriate speech-to-text algorithms.


# ------------------------------------------------------------
# 14. Understanding the CER Results
# ------------------------------------------------------------

# In the original lesson, the reported Character Error Rate
# was 0.0801, equivalent to 8.01%.
#
# CER evaluates differences between individual characters
# in the transcription and the ground truth.
#
# These differences can include:
#
# - Character substitutions.
# - Character deletions.
# - Character insertions.
# - Differences in punctuation.
# - Differences in capitalization.
#
# As we observed, the generated transcription may contain
# little or no punctuation.
#
# At first, the CER may appear relatively low compared
# to the WER.
#
# However, CER measures errors relative to the total number
# of characters in the reference transcription.
#
# For example, if a reference contains 471 characters,
# a CER of 0.0801 would correspond to approximately
# 38 character-level edit operations.
#
# This calculation is only an illustration. The actual
# character count and error rate depend on the reference
# and transcription being evaluated.
#
# CER is sensitive to differences in punctuation and
# capitalization, which can affect the accurate
# representation of written text.
#
# Therefore, even small differences can contribute
# to the overall character error rate.


# ------------------------------------------------------------
# 15. Improving Transcription Accuracy
# ------------------------------------------------------------

# The key takeaway is that our goal is to achieve
# lower WER and CER values.
#
# To accomplish this, we can either:
#
# 1. Process the audio file to improve the speech
#    recognition tool's performance.
#
# 2. Try a different speech recognition tool to determine
#    whether it produces more accurate results.
#
# As you may recall, the audio recording contains
# noticeable background noise.
#
# Background noise can interfere with speech recognition
# and contribute to transcription errors.
#
# In upcoming lessons, we will attempt to reduce
# some of this noise.
#
# However, noise reduction does not always improve
# transcription accuracy, so we should compare
# the results before and after processing.


# ------------------------------------------------------------
# 16. Preparing for Spectrogram Analysis
# ------------------------------------------------------------

# To investigate the audio noise properly, we will learn
# how to visualize spectrograms.
#
# A spectrogram is a visual representation of how
# an audio signal's frequency content changes over time.
#
# Spectrograms are useful for identifying:
#
# - Frequency patterns.
# - Dominant frequencies.
# - Background noise.
# - Changes in frequency content over time.
#
# By examining these characteristics, we can better
# understand the audio recording and identify
# potential sources of unwanted noise.
#
# This will help us prepare for the upcoming lessons
# on audio noise reduction.
