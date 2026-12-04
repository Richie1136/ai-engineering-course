
import whisper
from jiwer import wer, cer
import speech_recognition as sr
import os
import csv


recognizer = sr.Recognizer()


# ------------------------------------------------------------
# 1. Whisper AI: Transformer-Based Speech-to-Text
# ------------------------------------------------------------

# An innovative approach to speech recognition involves using
# Transformer-based models.
#
# These models can achieve high accuracy by effectively modeling
# long-range dependencies and context, making them useful for
# complex speech recognition tasks.

# Transformer-based speech recognition models trained on diverse
# audio data can handle different accents, dialects, and noisy
# environments, enhancing their robustness across transcription tasks.

# In this lesson, we'll explore Whisper by OpenAI, an advanced
# Transformer-based model for speech-to-text transcription.

# Whisper is pre-trained on a vast amount of audio data, making
# it effective across various speech recognition tasks.

# Whisper's extensive training enables it to handle various speech
# patterns and contexts, providing accurate transcriptions in
# challenging environments where simpler models might struggle.

# We'll use Whisper to transcribe the same audio file we previously
# processed using the SpeechRecognition library and Google's web
# speech recognition service to see whether we obtain better results.

# Larger models typically provide better transcription accuracy
# at the cost of increased computational resource requirements.

# We're choosing the base model because it provides a balance
# between transcription performance and resource requirements.


# ------------------------------------------------------------
# 2. Defining the Ground Truth and Audio File
# ------------------------------------------------------------

ground_truth = """My name is Ivan and I am excited to have you as part of our learning community!
Before we get started, I'd like to tell you a little bit about myself. I'm a sound engineer turned data scientist,
curious about machine learning and artificial intelligence. My professional background is primarily in media production,
with a focus on audio, IT, and communications"""

file_path = "speech_01.wav"


# ------------------------------------------------------------
# 3. Loading the Whisper Models
# ------------------------------------------------------------

# We can specify different model versions depending on the
# requirements of the task at hand.

# Available model versions include base, small, medium, and large.

model = whisper.load_model("base")

# We're also going to use the medium model to determine whether
# increasing the model size improves transcription accuracy.

medium_model = whisper.load_model("medium")


# ------------------------------------------------------------
# 4. Transcribing Audio Using the Medium Model
# ------------------------------------------------------------

# Using Whisper's transcribe() function to process the audio
# file with the medium model.

medium_result = medium_model.transcribe(file_path)

# print(medium_result)

# Example output:
#
# {
#     'text': " My name is Ivan and I am excited to have you as part of our learning community. Before we get started, I'd like to tell you a little bit about myself. I'm a sound engineer turned data scientist, curious about machine learning and artificial intelligence. My professional background is primarily in media production with a focus on audio, IT and communications.",
#     'segments': [
#         {
#             'id': 0,
#             'seek': 0,
#             'start': 0.0,
#             'end': 6.0,
#             'text': ' My name is Ivan and I am excited to have you as part of our learning community.',
#             'tokens': [50364, 1222, 1315, 307, 28893, 293, 286, 669, 2919, 281, 362, 291, 382, 644, 295, 527, 2539, 1768, 13, 50664],
#             'temperature': 0.0,
#             'avg_logprob': -0.14589160001730617,
#             'compression_ratio': 1.5319148936170213,
#             'no_speech_prob': 0.17900754511356354
#         },
#         {
#             'id': 1,
#             'seek': 0,
#             'start': 6.0,
#             'end': 10.0,
#             'text': " Before we get started, I'd like to tell you a little bit about myself.",
#             'tokens': [50664, 4546, 321, 483, 1409, 11, 286, 1116, 411, 281, 980, 291, 257, 707, 857, 466, 2059, 13, 50864],
#             'temperature': 0.0,
#             'avg_logprob': -0.14589160001730617,
#             'compression_ratio': 1.5319148936170213,
#             'no_speech_prob': 0.17900754511356354
#         },
#         {
#             'id': 2,
#             'seek': 0,
#             'start': 10.0,
#             'end': 16.0,
#             'text': " I'm a sound engineer turned data scientist, curious about machine learning and artificial intelligence.",
#             'tokens': [50864, 286, 478, 257, 1626, 11403, 3574, 1412, 12662, 11, 6369, 466, 3479, 2539, 293, 11677, 7599, 13, 51164],
#             'temperature': 0.0,
#             'avg_logprob': -0.14589160001730617,
#             'compression_ratio': 1.5319148936170213,
#             'no_speech_prob': 0.17900754511356354
#         },
#         {
#             'id': 3,
#             'seek': 0,
#             'start': 16.0,
#             'end': 23.0,
#             'text': ' My professional background is primarily in media production with a focus on audio, IT and communications.',
#             'tokens': [51164, 1222, 4843, 3678, 307, 10029, 294, 3021, 4265, 365, 257, 1879, 322, 6278, 11, 6783, 293, 15163, 13, 51514],
#             'temperature': 0.0,
#             'avg_logprob': -0.14589160001730617,
#             'compression_ratio': 1.5319148936170213,
#             'no_speech_prob': 0.17900754511356354
#         }
#     ],
#     'language': 'en'
# }


# ------------------------------------------------------------
# 5. Transcribing Audio Using the Base Model
# ------------------------------------------------------------

# Using Whisper's transcribe() function to process the audio
# file with the base model.

result = model.transcribe(file_path)

# print(result)

# Example output:
#
# {
#     'text': " My name is Yvonne and I am excited to have you as part of our learning community. Before we get started, I'd like to tell you a little bit about myself. I'm a sound engineer turned a scientist, curious about machine learning and artificial intelligence. My professional background is primarily in media production, with a focus on audio, IT and communications.",
#     'segments': [
#         {
#             'id': 0,
#             'seek': 0,
#             'start': 0.0,
#             'end': 6.6000000000000005,
#             'text': ' My name is Yvonne and I am excited to have you as part of our learning community.',
#             'tokens': [50364, 1222, 1315, 307, 398, 85, 22419, 293, 286, 669, 2919, 281, 362, 291, 382, 644, 295, 527, 2539, 1768, 13, 50694],
#             'temperature': 0.0,
#             'avg_logprob': -0.2986732083697652,
#             'compression_ratio': 1.5319148936170213,
#             'no_speech_prob': 0.4404640197753906
#         },
#         {
#             'id': 1,
#             'seek': 0,
#             'start': 6.6000000000000005,
#             'end': 9.6,
#             'text': " Before we get started, I'd like to tell you a little bit about myself.",
#             'tokens': [50694, 4546, 321, 483, 1409, 11, 286, 1116, 411, 281, 980, 291, 257, 707, 857, 466, 2059, 13, 50844],
#             'temperature': 0.0,
#             'avg_logprob': -0.2986732083697652,
#             'compression_ratio': 1.5319148936170213,
#             'no_speech_prob': 0.4404640197753906
#         },
#         {
#             'id': 2,
#             'seek': 0,
#             'start': 9.6,
#             'end': 15.4,
#             'text': " I'm a sound engineer turned a scientist, curious about machine learning and artificial",
#             'tokens': [50844, 286, 478, 257, 1626, 11403, 3574, 257, 12662, 11, 6369, 466, 3479, 2539, 293, 11677, 51134],
#             'temperature': 0.0,
#             'avg_logprob': -0.2986732083697652,
#             'compression_ratio': 1.5319148936170213,
#             'no_speech_prob': 0.4404640197753906
#         },
#         {
#             'id': 3,
#             'seek': 0,
#             'start': 15.4,
#             'end': 16.4,
#             'text': ' intelligence.',
#             'tokens': [51134, 7599, 13, 51184],
#             'temperature': 0.0,
#             'avg_logprob': -0.2986732083697652,
#             'compression_ratio': 1.5319148936170213,
#             'no_speech_prob': 0.4404640197753906
#         },
#         {
#             'id': 4,
#             'seek': 0,
#             'start': 16.4,
#             'end': 20.84,
#             'text': ' My professional background is primarily in media production, with a focus on audio,',
#             'tokens': [51184, 1222, 4843, 3678, 307, 10029, 294, 3021, 4265, 11, 365, 257, 1879, 322, 6278, 11, 51406],
#             'temperature': 0.0,
#             'avg_logprob': -0.2986732083697652,
#             'compression_ratio': 1.5319148936170213,
#             'no_speech_prob': 0.4404640197753906
#         },
#         {
#             'id': 5,
#             'seek': 0,
#             'start': 20.84,
#             'end': 22.84,
#             'text': ' IT and communications.',
#             'tokens': [51406, 6783, 293, 15163, 13, 51506],
#             'temperature': 0.0,
#             'avg_logprob': -0.2986732083697652,
#             'compression_ratio': 1.5319148936170213,
#             'no_speech_prob': 0.4404640197753906
#         }
#     ],
#     'language': 'en'
# }


# While a GPU can significantly reduce processing time,
# Whisper can also run on a CPU, although transcription
# may take considerably longer.

# The result variable contains a dictionary with information
# about the transcription process.

# For now, we'll access the value associated with the text
# key and store it in a separate variable, making it available
# for later use.


# ------------------------------------------------------------
# 6. Extracting the Transcribed Text
# ------------------------------------------------------------

transcribed_text_whisper = result["text"]

transcribed_text_whisper_medium = medium_result["text"]

# print(transcribed_text_whisper)

# The resulting text contains punctuation and capitalization.

# The transcription appears relatively accurate and well-formed,
# and the verb "turn" is correctly represented in its past
# tense form, "turned."

# However, some transcription errors remain.

# My name is Yvonne and I am excited to have you as part of our learning community.
# Before we get started, I'd like to tell you a little bit about myself.
# I'm a sound engineer turned a scientist, curious about machine learning and
# artificial intelligence. My professional background is primarily in media production,
# with a focus on audio, IT and communications.

# The language key contains the language identified by Whisper
# during automatic language detection.

# print(result["language"])  # 'en'


# ------------------------------------------------------------
# 7. Evaluating Transcription Accuracy
# ------------------------------------------------------------

# Evaluating the transcriptions using the well-known metrics
# Word Error Rate (WER) and Character Error Rate (CER).

# We'll also use the transcription function from our previous
# lessons to transcribe the filtered audio file using Google's
# web speech recognition service.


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


output_file = "filtered_speech_01.wav"

transcribed_text_preemphasis = transcribe_audio(output_file)

if transcribed_text_preemphasis is not None:

    # Displaying the transcription generated by Google Web Speech.

    print(transcribed_text_preemphasis)

else:

    # If Google's speech recognition service failed, its
    # transcription is unavailable.

    print("Google Web Speech transcription failed.")


# ------------------------------------------------------------
# 8. Calculating WER and CER for Whisper
# ------------------------------------------------------------

# Calculating Word Error Rate and Character Error Rate
# for the Whisper base model.

calculated_wer = wer(
    ground_truth,
    transcribed_text_whisper
)

calculated_cer = cer(
    ground_truth,
    transcribed_text_whisper
)

# Calculating Word Error Rate and Character Error Rate
# for the Whisper medium model.

calculated_wer_medium = wer(
    ground_truth,
    transcribed_text_whisper_medium
)

calculated_cer_medium = cer(
    ground_truth,
    transcribed_text_whisper_medium
)

# Displaying the calculated error rates.

print(f"WER: {calculated_wer:.4f}")  # 0.1724
print(f"CER: {calculated_cer:.4f}")  # 0.0360

print(f"WER Medium: {calculated_wer_medium:.4f}")  # 0.1379
print(f"CER Medium: {calculated_cer_medium:.4f}")  # 0.0194

# In this example, the transcriptions are significantly more
# accurate than the previous Google Web Speech transcription,
# with fewer word-level and character-level errors.

# This improvement demonstrates the effectiveness of using
# Whisper for speech-to-text tasks in this particular example.

# Based on the reported WER and CER results, the medium model
# produced a more accurate transcription than the base model.


# ------------------------------------------------------------
# 9. Understanding How Whisper Works
# ------------------------------------------------------------

# Let's take a look at what happened behind the scenes.


# 1. Preprocessing

# First, Whisper prepares the audio signal by converting it
# into the format and sample rate expected by the model.

# Next, the audio is converted into a log-Mel spectrogram
# using the Mel scale.

# As we previously discussed, the Mel scale represents
# frequencies in a way that approximates human perception
# of pitch.

# The Mel scale provides finer frequency resolution at lower
# frequencies and coarser resolution at higher frequencies.

# Using this scale, the model receives an audio representation
# that helps it identify patterns in speech.


# 2. Acoustic Modeling - Encoder

# After preprocessing, Whisper's Transformer-based encoder
# analyzes the log-Mel spectrogram and converts it into
# a latent representation.

# This learned representation captures important acoustic
# characteristics of the speech, including information
# associated with phonemes.

# Although it does not resemble the original waveform or
# spectrogram, the latent representation contains audio
# features that the model can use to recognize speech.


# 3. Language Modeling - Decoder

# Whisper then uses its Transformer-based decoder to
# generate text from the encoded audio representation.

# The decoder uses both the encoded audio information and
# the context of previously generated text to determine
# which words are most appropriate in the transcription.

# For example, consider the following sentence:
#
# "My name is Ivan and I am excited to have you as part
# of our learning community."

# The model uses the surrounding words and linguistic
# patterns, along with the audio information, to generate
# the transcription.

# In this example, the base model incorrectly transcribed
# "Ivan" as "Yvonne," according to our reference transcription.

# This may be influenced by similarities in pronunciation
# and patterns learned during training.

# However, we cannot determine the exact reason for this
# particular error from the transcription alone.

# Context helps the model produce more accurate
# transcriptions, although recognition errors can still occur.

# The model also uses context in sentences such as:
#
# "I'm a sound engineer turned data scientist."

# The surrounding words help the model recognize that
# "engineer" is more appropriate than a similar-sounding
# word such as "energy."

# The context also helps the model recognize that "turned"
# is more appropriate than "turn" in this sentence.

# The decoder continually uses relationships between
# previously generated words and the encoded audio to
# produce a coherent transcription.


# 4. Postprocessing

# Whisper generates text that includes punctuation,
# capitalization, and special characters.

# Much of this formatting is learned during training and
# generated directly by the decoder rather than being
# added entirely through a separate postprocessing step.

# The generated tokens are converted into readable text,
# producing the final transcription.

# In the next lesson, we'll learn how to transcribe
# multiple audio files and save the results in a table.

# This is an important skill when working with real-world
# audio datasets.


# ------------------------------------------------------------
# 10. Transcribing Multiple Audio Files from a Directory
# ------------------------------------------------------------

# We've covered a lot of ground in speech recognition.

# We've transcribed an audio file using both the
# SpeechRecognition library and OpenAI's Transformer-based
# Whisper model.

# However, within companies, audio data is often stored
# across multiple files, whether they contain recorded
# phone calls, customer conversations, or interviews.

# As a data scientist, analyst, or audio professional,
# handling and transcribing multiple audio files is an
# important skill.

# This ability is particularly useful when dealing with
# large datasets because it allows us to efficiently
# convert large amounts of audio information into
# accessible text data.

# It opens the door to techniques such as sentiment
# analysis, training machine learning models, and
# transforming unstructured audio into structured text.

# This simplifies the process of extracting insights
# and making data-driven decisions.


# ------------------------------------------------------------
# 11. Defining the Audio Directory
# ------------------------------------------------------------

# First, we specify the path to the directory where all
# of our audio files are stored.

# We'll transcribe eight audio files in this demonstration
# to illustrate the technique.

# In real-world scenarios, however, we may be working
# with tens or even hundreds of recordings.

# The same general approach can be applied whether
# we have 8 or 800 audio files.

# In this lesson, we'll demonstrate the overall approach,
# which can also be applied to larger datasets.

directory_path = "Recordings"


# ------------------------------------------------------------
# 12. Creating the Directory Transcription Function
# ------------------------------------------------------------

# Creating a function to handle the transcription process
# for the audio files stored in the directory.


def transcribe_directory_whisper(directory_path):

    # Creating an empty list to store the transcription
    # results for each audio file.
    #
    # Each entry in the list will be a dictionary containing
    # the file name and its corresponding transcription.

    transcriptions = []

    # To achieve this, we'll use a for loop to iterate
    # through all the entries in the directory.

    # We'll use the os.listdir() function from the os module
    # to retrieve the names of the entries in the directory.

    for file_name in os.listdir(directory_path):

        # Inside the loop, we'll add a condition to process
        # only entries whose names end with the .wav extension.
        #
        # The endswith() method checks whether the file name
        # ends with ".wav".
        #
        # If it does, the code inside the if block will
        # be executed. Otherwise, the entry will be skipped.

        if file_name.endswith(".wav"):

            # For each WAV file, we need to construct the
            # full path to the file using os.path.join().
            #
            # As arguments, we'll combine the directory path
            # and the file name to create a complete path
            # pointing to the location of the audio file.
            #
            # We'll store the result in the files_path variable.

            files_path = os.path.join(directory_path, file_name)

            # Transcribing the audio file using the
            # Whisper base model.

            result = model.transcribe(files_path)

            # Extracting the transcribed text from the
            # result dictionary.

            transcription = result["text"]

            # Appending the file name and transcribed text
            # to the transcriptions list.
            #
            # Each dictionary contains two keys:
            #
            # "file_name" - The name of the audio file.
            # "transcription" - The corresponding transcribed text.

            transcriptions.append({
                "file_name": file_name,
                "transcription": transcription
            })

    # After the loop finishes processing all the files,
    # the function returns the complete list of transcriptions.

    return transcriptions


# ------------------------------------------------------------
# 13. Transcribing the Audio Files
# ------------------------------------------------------------

# To obtain the transcriptions for all the audio files,
# we call the function and pass the directory path
# as an argument.

transcriptions = transcribe_directory_whisper(directory_path)

# print(transcriptions)

# Example output:
#
# [
#     {
#         'file_name': 'Track8.wav',
#         'transcription': " From the website cookies you've been asked to accept while surfing the web to the sonification of a super massive black hole."
#     },
#     {
#         'file_name': 'Track2.wav',
#         'transcription': ' My professional background is primarily in media production with a focus on audio, IT, and communications.'
#     },
#     {
#         'file_name': 'Track3.wav',
#         'transcription': " Over the years, I've developed a strong interest in digital signal processing sound and music computing."
#     },
#     {
#         'file_name': 'Track1.wav',
#         'transcription': " I'm a sound engineer turned data scientist. Curious about machine learning and artificial intelligence."
#     },
#     {
#         'file_name': 'Track4.wav',
#         'transcription': ' As a graduate of Sound Engineering, I make it a priority to strike a balance between art and technology and my work.'
#     },
#     {
#         'file_name': 'Track5.wav',
#         'transcription': ' I believe that nowadays, data is the key to everything.'
#     },
#     {
#         'file_name': 'Track7.wav',
#         'transcription': ' But it can also give you efficient methodologies for solving problems.'
#     },
#     {
#         'file_name': 'Track6.wav',
#         'transcription': ' Not only can it provide a rational explanation for complicated scientific puzzles.'
#     }
# ]

# We can now see the name of each track alongside its
# corresponding transcription.

# The transcriptions appear relatively accurate, although
# they should be compared with the original recordings
# to verify their accuracy.

# In the next lesson, we'll demonstrate how to store
# these transcriptions in a CSV file, making them ready
# for further analysis and experiments.


# ------------------------------------------------------------
# 14. Saving Audio Transcriptions to a CSV File
# ------------------------------------------------------------

# This lesson explores how to save audio transcriptions
# as a CSV file.

# This is an important skill for anyone working with
# large volumes of audio data.

# Storing transcriptions in CSV format organizes the data
# and makes it easier to analyze, share, and integrate
# with other tools and software.

# Whether we're performing sentiment analysis, training
# machine learning models, or simply managing a collection
# of transcriptions, having the data in a structured and
# accessible format is essential.


# ------------------------------------------------------------
# 15. Defining the CSV Output File
# ------------------------------------------------------------

# Defining the name of the CSV file where we want to
# save our transcriptions.

# Unless we specify a different path, this file will be
# created in the current working directory.

output_file = "transcriptions.csv"


# ------------------------------------------------------------
# 16. Opening the CSV File
# ------------------------------------------------------------

# Opening the file using Python's built-in open() function.

# The mode="w" argument indicates that we're opening
# the file in write mode.

# If the file already exists, its existing contents
# will be overwritten.

# Setting newline="" prevents unwanted newline handling
# when writing CSV rows, helping avoid extra blank lines
# between rows on certain operating systems.

# Using the with statement allows us to open the file
# and automatically close it when the block finishes.

with open(output_file, mode="w", newline="") as file:

    # Creating a CSV writer object using Python's csv module.
    #
    # The csv.writer() function takes the file object as
    # an argument and prepares it for writing rows of
    # data into the CSV file.

    writer = csv.writer(file)

    # The first row will be a header that labels the columns.

    # Using the writerow() method to write the header row
    # to the CSV file.
    #
    # The strings "Track Number", "File Name", and
    # "Transcription" represent the column names.

    writer.writerow([
        "Track Number",
        "File Name",
        "Transcription"
    ])


    # --------------------------------------------------------
    # 17. Writing the Transcriptions to the CSV File
    # --------------------------------------------------------

    # Now we need to write the actual data into the CSV file.
    #
    # For this purpose, we'll use another for loop to
    # iterate through the list of transcriptions.

    # The transcription variable represents the current
    # dictionary from the transcriptions list.

    # The enumerate() function allows us to iterate through
    # the list while keeping track of each entry's position.

    # We pass the transcriptions list to enumerate() and
    # specify start=1 to ensure that our numbering begins
    # at one instead of zero.

    for number, transcription in enumerate(transcriptions, start=1):

        # Using the writerow() method to add a new row to
        # the CSV file for each transcription in the loop.

        # First, we'll pass the number, which indicates
        # the position of the audio file in our list.
        #
        # This number represents the row's sequential
        # position, not necessarily the track number
        # contained in the original file name.

        # Next, we'll access transcription["file_name"],
        # which retrieves the audio file's name from
        # the dictionary.
        #
        # This ensures that the file name is correctly
        # listed in our CSV file.

        # Finally, we'll access transcription["transcription"],
        # which retrieves the transcribed text from
        # the dictionary.

        # By passing these three values, we ensure that
        # each row in our CSV file contains a sequential
        # number, file name, and corresponding transcription.

        writer.writerow([
            number,
            transcription["file_name"],
            transcription["transcription"]
        ])


# ------------------------------------------------------------
# 18. Understanding the CSV Results
# ------------------------------------------------------------

# Inside transcriptions.csv, we can clearly see the
# sequential track number, the name of each audio file,
# and its corresponding transcription.

# By structuring our transcriptions in a CSV file,
# we organize our data and prepare it for deeper analysis.

# This method is applicable whether we're working with
# a few audio files or a large dataset.

# Once our transcriptions are neatly organized, we can
# efficiently perform sentiment analysis, keyword
# extraction, or even use the data to train other
# machine learning models.
