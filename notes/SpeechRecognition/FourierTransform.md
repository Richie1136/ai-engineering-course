# Frequency-Domain Feature Extraction: Fourier Transform

## 1. Introduction to Frequency-Domain Feature Extraction

The process of extracting **frequency-domain audio features** is similar to time-domain feature extraction.

The first two steps are the same:

1. **Analog-to-Digital Conversion:** Convert the original analog audio signal into digital samples.
2. **Framing:** Divide the digital signal into smaller groups of samples for analysis.

The next step is to transform the audio signal from the **time domain** into the **frequency domain**.

This transformation allows us to analyze the frequencies present in an audio signal and understand how much each frequency contributes to the overall sound.

One of the most important mathematical techniques used for this process is the **Fourier transform**, named after the French mathematician and physicist Jean-Baptiste Joseph Fourier.

---

## 2. Why Do We Need the Frequency Domain?

A time-domain representation shows how an audio signal's amplitude changes over time.

While this information is useful, it does not directly show which frequencies are present in the signal.

Frequency information is important for analyzing speech characteristics such as:

- Vowels
- Consonants
- Pitch
- Harmonics
- Acoustic patterns

For example, different speech sounds contain different frequency characteristics.

By transforming audio into the frequency domain, we can examine these characteristics more easily.

**Key takeaway:** The time domain shows how a signal changes over time, while the frequency domain reveals the frequencies that make up the signal.

---

## 3. Understanding the Fourier Transform

The **Fourier transform** is a mathematical technique that decomposes a signal into its frequency components.

It allows us to identify which frequencies are present and measure their relative contributions.

### 3.1 Example: A Guitar Chord

Imagine someone playing a chord on a guitar.

A chord is a complex sound because it contains multiple notes played simultaneously.

Each note has its own fundamental frequency and additional harmonic components.

When these sounds combine, they produce a complex waveform.

Looking at the waveform in the time domain, it may be difficult to identify the individual frequency components.

The Fourier transform helps separate the combined signal into its constituent frequencies.

For example, it can reveal:

- Which frequencies are present.
- Which frequencies have stronger magnitudes.
- How different frequency components contribute to the overall sound.

This makes it easier to analyze the characteristics of the guitar chord.

### 3.2 How Does the Fourier Transform Help?

Think of the Fourier transform as a way of turning a complex sound into a clearer representation of its frequency components.

Instead of examining only the combined waveform, we can analyze the frequencies that contribute to it.

This is particularly useful in audio processing because many important sound characteristics are easier to identify in the frequency domain.

---

## 4. Discrete Fourier Transform (DFT)

The **Discrete Fourier Transform (DFT)** is a mathematical operation used to analyze the frequency content of a finite sequence of digital samples.

Because computers process digital audio as numerical samples, the DFT is especially useful in digital signal processing.

### 4.1 How Does the DFT Work?

The DFT takes a sequence of samples from the time domain and converts it into a frequency-domain representation.

The resulting values describe the magnitude and phase of different frequency components.

The magnitude spectrum helps us understand which frequencies contribute most strongly to the signal.

### 4.2 Example: Analyzing a Guitar Chord

Suppose we record a guitar chord.

The digital recording contains samples representing the combined sound of the notes.

By applying the DFT, we can identify peaks in the frequency spectrum corresponding to the notes and their harmonics.

This allows us to analyze the chord's frequency content.

### 4.3 Limitation of the DFT

When the DFT is applied to an entire recording, it provides a frequency representation of that recording as a whole.

However, it does not directly show when specific frequencies occurred.

For example, we might identify several frequencies in a recording without knowing whether they occurred simultaneously or at different times.

To examine how frequencies change over time, we use another technique called the **Short-Time Fourier Transform (STFT)**.

---

## 5. Short-Time Fourier Transform (STFT)

The **Short-Time Fourier Transform (STFT)** analyzes the frequency content of an audio signal over successive short time intervals.

Instead of applying one Fourier transform to the entire recording, the STFT applies Fourier analysis to multiple frames.

This creates a **time-frequency representation** showing how the signal's frequency content changes over time.

### 5.1 How Does the STFT Work?

The process involves:

1. Dividing the audio signal into short, often overlapping frames.
2. Applying a window function to each frame.
3. Computing the Fourier transform of each windowed frame.
4. Combining the results into a time-frequency representation.

This allows us to identify both the frequencies present and approximately when they occur.

### 5.2 Why Is the STFT Important?

Speech is constantly changing.

As we speak, different phonemes, syllables, and words produce different acoustic patterns.

The STFT helps track these changes over time.

This makes it useful for:

- Analyzing phonemes
- Identifying changes in speech frequency patterns
- Examining voiced and unvoiced sounds
- Detecting certain types of noise
- Supporting audio feature extraction

The STFT does not automatically recognize phonemes or remove noise, but it provides information that speech recognition and audio processing algorithms can use.

---

## 6. Example: Analyzing a Song

Imagine analyzing a song containing vocals and multiple instruments.

Throughout the recording:

- The singer changes pitch.
- Different instruments begin and stop playing.
- Notes change.
- The overall frequency content evolves.

### Using the DFT

If we apply the DFT to the entire song, we obtain an overall representation of its frequency content.

This can reveal which frequencies are prominent across the recording.

However, it does not directly identify when particular instruments or notes were present.

### Using the STFT

The STFT allows us to track how the frequency content changes throughout the song.

For example, it can help reveal:

- When different notes are played.
- How the singer's pitch changes.
- When instruments enter or exit.
- How the frequency distribution evolves over time.

This makes the STFT especially useful for analyzing audio signals whose characteristics change continuously.

**Key takeaway:** The DFT analyzes the frequency content of a selected signal or segment, while the STFT analyzes frequency content across successive time intervals.

---

## 7. DFT vs. STFT

| Feature | DFT | STFT |
|---|---|---|
| Full name | Discrete Fourier Transform | Short-Time Fourier Transform |
| Main purpose | Analyze frequency content | Analyze frequency content over time |
| Input | A finite sequence of samples | Multiple short, usually overlapping frames |
| Output | Frequency spectrum | Time-frequency representation |
| Time information | Limited when applied to an entire recording | Preserves approximate timing information |
| Example | Identify frequencies present in a guitar chord | Track how frequencies change throughout a song |
| Speech recognition | Frequency analysis of audio segments | Analysis of changing speech characteristics |

### Important Distinction

The STFT is not a completely separate mathematical alternative to the DFT.

Instead, the STFT repeatedly applies Fourier analysis to short, windowed sections of a signal.

Both techniques are important in digital audio processing.

---

## 8. Frequency-Domain Feature Extraction Process

The complete process can be summarized as follows.

### Step 1: Analog-to-Digital Conversion

Convert the original analog sound signal into digital audio samples.

### Step 2: Framing

Divide the digital signal into smaller, often overlapping frames.

### Step 3: Fourier Transform

Apply a Fourier transform to analyze the frequency content of the audio.

For time-varying audio, the STFT is commonly used to analyze successive frames.

### Step 4: Feature Computation

Calculate frequency-domain features from the resulting spectral representation.

Examples include:

- Spectral Centroid
- Spectral Bandwidth
- Spectral Contrast

### Step 5: Feature Collection or Aggregation

Organize the extracted features for further analysis.

Depending on the application, we may:

- Preserve frame-level features to track changes over time.
- Aggregate features into summary statistics representing the recording.

For speech recognition, preserving the sequence of features is often important because the timing and order of speech sounds carry meaning.

### Process Overview

**Analog Audio → Digital Samples → Framing → Fourier Analysis → Frequency-Domain Features → Machine Learning Input**

---

## 9. Why Is Fourier Analysis Important for Speech Recognition?

Fourier analysis provides a way to examine the frequency characteristics of spoken language.

Different speech sounds produce different patterns of acoustic energy across frequencies.

By analyzing these patterns, speech recognition systems can obtain useful information about:

- Phonetic characteristics
- Vowel and consonant differences
- Pitch and harmonics
- Changes in speech over time
- Acoustic characteristics of recorded speech

The DFT and STFT provide foundational tools for extracting and analyzing this information.

Although modern speech recognition models may learn representations directly from audio waveforms, Fourier-based techniques remain widely used in audio processing and speech analysis.

---

## 10. Key Takeaways

**Frequency-domain feature extraction** analyzes the frequencies present in an audio signal.

**Fourier Transform** is a mathematical technique that decomposes a signal into frequency components.

**Discrete Fourier Transform (DFT)** analyzes the frequency content of a finite sequence of digital samples.

**Short-Time Fourier Transform (STFT)** applies Fourier analysis to successive short sections of audio to track frequency changes over time.

**Time-domain representations** show how signal amplitude changes over time.

**Frequency-domain representations** show the distribution of frequency components.

**Time-frequency representations** show how frequency content changes over time.

Both DFT and STFT are foundational tools for audio analysis, feature extraction, and speech recognition.

---

## 11. What's Next?

In the next lesson, we'll explore the fundamentals of **acoustic modeling and language modeling**.

These concepts help explain how speech recognition systems use acoustic information and language patterns to identify spoken words.

Understanding Fourier analysis provides a foundation for learning how these models process and interpret speech.