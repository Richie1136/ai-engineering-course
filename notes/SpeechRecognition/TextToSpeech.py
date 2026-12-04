
from gtts import gTTS
import os


# ------------------------------------------------------------
# 1. Introduction to Text-to-Speech (TTS)
# ------------------------------------------------------------

# This is the concluding lesson of the practical example
# section of our Speech Recognition course.

# Throughout this section, we've explored two essential
# methods for converting speech into text.

# Speech-to-Text (STT):
#
# - SpeechRecognition (Google Web Speech)
# - Whisper AI

# In this final practical lesson, we'll switch gears and
# briefly discuss the reverse process: Text-to-Speech (TTS).

# While our primary focus has been on speech-to-text,
# there are many scenarios where converting text back
# into speech is incredibly useful.

# Text-to-speech can be employed in various applications,
# including virtual assistants, AI-driven chatbots,
# assistive technologies for people with visual impairments,
# language learning, and content creation.


# ------------------------------------------------------------
# 2. Implementing Text-to-Speech Using gTTS
# ------------------------------------------------------------

# For this purpose, we'll use the Google Text-to-Speech
# (gTTS) library.

# gTTS is a popular and easy-to-use Python library that
# interfaces with Google Translate's text-to-speech service.

# It provides a straightforward way to convert written
# text into spoken audio and is freely available to install.

# The library requires an internet connection to generate
# speech through Google's service.


# ------------------------------------------------------------
# 3. Defining the Text
# ------------------------------------------------------------

# Creating a variable to store the string containing
# the text that we want the tool to pronounce.

text = """
Thank you for taking the time to watch our course on speech recognition! This concludes the final lesson of this section.
See you soon!
"""


# ------------------------------------------------------------
# 4. Creating the Text-to-Speech Object
# ------------------------------------------------------------

# Initializing a variable to store an instance of the
# gTTS class from the Google Text-to-Speech library.

# We'll pass two important arguments to this class:
#
# - text: The string containing the text we want to
#   convert into speech.
#
# - lang: The language of the text. In this example,
#   "en" specifies English.

tts = gTTS(text, lang="en")


# ------------------------------------------------------------
# 5. Saving the Generated Speech
# ------------------------------------------------------------

# Using the save() method on the tts object to save
# the generated speech into an audio file.

# This method retrieves the generated speech data and
# writes it to the specified file, creating an MP3
# audio file.

tts.save("output.mp3")


# ------------------------------------------------------------
# 6. Playing the Generated Audio
# ------------------------------------------------------------

# Using the system() function from Python's os module
# to execute the following terminal command:
#
# afplay output.mp3

# The afplay command is a macOS command-line audio
# playback utility.

# It plays the generated MP3 file directly, allowing
# us to hear the spoken version of the text.

os.system("afplay output.mp3")


# ------------------------------------------------------------
# 7. Concluding the Practical Speech Recognition Section
# ------------------------------------------------------------

# Throughout this section, we've explored the essentials
# of audio processing and demonstrated how to transcribe
# audio files using two different speech recognition methods.

# We've also:
#
# - Examined background noise in audio recordings.
#
# - Visualized audio signals using spectrograms.
#
# - Applied noise reduction techniques to audio signals.
#
# - Evaluated transcription accuracy using Word Error
#   Rate (WER) and Character Error Rate (CER).
#
# - Transcribed multiple audio files sequentially.
#
# - Stored transcription results in a CSV file.
#
# - Reversed the speech-to-text process by demonstrating
#   a straightforward text-to-speech method.

# These practical examples provide a solid foundation
# in speech recognition and audio processing.

# In the next section, we'll wrap up this topic and
# discuss modern practices, challenges, and limitations.
