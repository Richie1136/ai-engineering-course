# Audio Features

## 1. Introduction to Audio Features

**Audio features** are measurable characteristics of sound that help us analyze, describe, and interpret audio signals.

These features provide information about properties such as:

- **Pitch:** How high or low a sound is.
- **Loudness:** How strong or quiet a sound is perceived to be.
- **Rhythm:** Patterns of sound and silence over time.
- **Timbre:** The distinctive tonal quality or character of a sound.
- **Temporal patterns:** How a sound changes over time.

By extracting these characteristics, machine learning systems can identify patterns in audio recordings.

This makes audio features useful for tasks such as:

- Speech recognition
- Sound classification
- Speaker analysis
- Emotion recognition
- Audio processing

In this course, we'll use pretrained models to convert spoken language into text.

Although these models handle much of the audio processing automatically, understanding the underlying features helps us better understand how speech recognition works.

Later, we'll explore parameters related to audio processing and how adjusting them can influence model performance.

---

## 2. Categories of Audio Features

Audio features can be divided into three main categories.

| Category | Description | Main focus |
|---|---|---|
| Time-domain | Features extracted directly from the audio waveform | How sound changes over time |
| Frequency-domain | Features derived from the frequency content of audio | Which frequencies are present |
| Time-frequency-domain | Features describing frequency information across time | How frequency patterns evolve |

Each category provides different information about an audio signal.

Together, these features help us understand the characteristics of speech and other sounds.

---

# Part I: Time-Domain Audio Features

## 3. Understanding Time-Domain Features

**Time-domain features** are extracted directly from an audio waveform.

They describe how a signal's amplitude and other characteristics change over time.

These features can help identify:

- When a sound begins or ends
- Changes in signal intensity
- Speech activity
- Periodic patterns
- Differences between speech and certain types of noise

The four time-domain features covered in this lesson are:

1. Zero-Crossing Rate (ZCR)
2. Root-Mean-Square (RMS) Energy
3. Temporal Centroid
4. Amplitude Envelope

---

## 4. Zero-Crossing Rate (ZCR)

**Zero-Crossing Rate (ZCR)** measures how frequently an audio signal crosses the zero-amplitude line.

A zero crossing occurs when the waveform changes from:

- Positive to negative, or
- Negative to positive.

Imagine a waveform moving above and below a horizontal line representing zero amplitude.

Each time the signal crosses that line, a zero crossing occurs.

ZCR measures how frequently these crossings happen within a given interval.

### 4.1 High vs. Low Zero-Crossing Rates

**High ZCR**

A high zero-crossing rate means the waveform crosses the zero line frequently.

This can be associated with:

- High-frequency signals
- Certain unvoiced consonants
- Some types of background noise

**Low ZCR**

A low zero-crossing rate means the waveform crosses the zero line less frequently.

This is often associated with:

- Lower-frequency signals
- Voiced speech sounds
- Certain vowel sounds

For a simple sinusoidal signal, higher frequency generally produces more zero crossings per second.

However, for complex audio, ZCR also depends on noise and waveform characteristics.

### 4.2 ZCR in Speech Recognition

Zero-crossing rate can help distinguish between different types of speech sounds.

For example:

- **Voiced sounds**, such as many vowels, often have relatively low ZCR.
- **Unvoiced sounds**, such as /s/ and /f/, often have higher ZCR.

ZCR can also contribute to identifying noisy audio regions.

However, a high ZCR does not automatically mean a signal contains background noise.

Some legitimate speech sounds naturally produce high zero-crossing rates.

**Key takeaway:** ZCR provides useful information about waveform changes and can support speech analysis, sound classification, and speech segmentation.

---

## 5. Root-Mean-Square (RMS) Energy

**Root-Mean-Square (RMS)** measures the effective amplitude of an audio signal over a given interval.

It provides an estimate of the signal's strength or energy-related level.

### 5.1 Why Use RMS?

Audio waveforms contain both positive and negative amplitude values.

If we calculate a simple arithmetic average, positive and negative values may cancel each other out.

For example, consider these amplitude values:

- 2
- -2
- 2
- -2

Their arithmetic average is zero, even though the signal clearly contains energy.

RMS avoids this problem by squaring the values before averaging them.

### 5.2 How RMS Is Calculated

The calculation involves three steps:

1. Square each amplitude value.
2. Calculate the average of the squared values.
3. Take the square root of that average.

The formula is:

\[
\text{RMS} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}x_i^2}
\]

Where:

- \(N\) = Number of samples
- \(x_i\) = Amplitude of each sample

### 5.3 RMS in Speech Recognition

RMS is useful for identifying differences between:

- Speech and silence
- Loud and quiet audio segments
- Strong and weak signal regions

For example, a recording containing spoken sentences separated by silence will generally have higher RMS values during speech and lower RMS values during silent sections.

RMS can therefore help identify when speech activity occurs.

**Key takeaway:** RMS measures the effective amplitude of an audio signal and provides useful information about signal strength over time.

---

## 6. Temporal Centroid

The **temporal centroid** represents the balance point of a sound's energy distribution over time.

It helps identify where the energy of an audio recording is concentrated.

### 6.1 Understanding the Temporal Centroid

Imagine a song that:

1. Begins quietly.
2. Gradually becomes louder.
3. Reaches a powerful chorus.
4. Becomes quiet again.

If most of the song's energy is concentrated around the chorus, the temporal centroid will be located closer to that section.

The temporal centroid is similar to the balance point of a seesaw.

The position depends on how the signal's energy is distributed across time.

### 6.2 Example: Uneven Energy Distribution

Suppose a song starts softly, remains loud for most of its duration, and then quickly fades.

The temporal centroid will shift toward the longer, louder section.

It does not necessarily occur at the exact midpoint of the recording.

Instead, it reflects the center of the signal's energy distribution.

### 6.3 Temporal Centroid in Speech Analysis

Temporal centroid can help identify where prominent audio activity is concentrated.

This may be useful when analyzing:

- Short speech segments
- Sound events
- Unevenly distributed audio energy
- The timing of prominent acoustic activity

**Key takeaway:** Temporal centroid identifies the energy-weighted center of an audio signal over time.

---

## 7. Amplitude Envelope

The **amplitude envelope** describes how the amplitude of a sound changes over time.

In simpler terms, it shows how a sound grows stronger, remains at a certain level, and eventually fades.

### 7.1 Example: Pressing a Piano Key

Imagine pressing a piano key.

The sound:

1. Begins when the key is struck.
2. Quickly reaches a strong amplitude.
3. Gradually decreases.
4. Eventually fades away.

These changes form the sound's amplitude envelope.

Common envelope stages include:

- **Attack:** The initial rise in amplitude.
- **Decay:** The reduction in amplitude after the initial peak.
- **Sustain:** The level maintained while the sound continues, where applicable.
- **Release:** The final decrease toward silence.

These stages are often described using the ADSR model.

### 7.2 Amplitude Envelope in Speech Recognition

Speech also contains changes in amplitude.

For example, when someone speaks a word, the signal may:

- Begin quietly.
- Increase in amplitude.
- Reach a stronger region.
- Decrease toward the end.

Tracking these changes can help identify:

- Speech boundaries
- Syllable patterns
- Changes in emphasis
- Sound duration

**Key takeaway:** The amplitude envelope describes how a sound's strength evolves over time.

---

## 8. Summary of Time-Domain Features

| Feature | What it measures | Why it matters |
|---|---|---|
| Zero-Crossing Rate | Frequency of waveform sign changes | Helps distinguish certain speech and noise characteristics |
| RMS Energy | Effective signal amplitude | Helps identify speech activity and signal strength |
| Temporal Centroid | Center of energy distribution over time | Identifies prominent temporal regions |
| Amplitude Envelope | Changes in amplitude over time | Helps analyze speech timing and intensity patterns |

These features provide a foundation for understanding how audio signals behave over time.

---

# Part II: Frequency-Domain Audio Features

## 9. Understanding Frequency-Domain Features

While time-domain features describe how a signal changes over time, **frequency-domain features** describe the frequencies present in the signal.

Instead of examining the waveform directly, we analyze how its energy or magnitude is distributed across different frequencies.

This allows us to study the tonal and spectral characteristics of sound.

The three frequency-domain features covered in this lesson are:

1. Spectral Centroid
2. Spectral Bandwidth
3. Spectral Contrast

---

## 10. Spectral Centroid

The **spectral centroid** represents the weighted center of a sound's frequency spectrum.

It is commonly associated with the perceived brightness of a sound.

The spectral centroid is typically measured in hertz (Hz).

### 10.1 Understanding Spectral Centroid

Imagine a sound containing both bass and treble frequencies.

If more spectral magnitude is concentrated at higher frequencies, the spectral centroid shifts upward.

If more is concentrated at lower frequencies, the centroid shifts downward.

**Higher spectral centroid:**

- Greater emphasis on higher frequencies
- Often associated with brighter sounds

**Lower spectral centroid:**

- Greater emphasis on lower frequencies
- Often associated with darker or deeper sounds

The spectral centroid is not necessarily the same as the fundamental frequency or perceived pitch.

### 10.2 Example: Music

Consider a rap song.

When the bass and kick drum dominate, the spectral centroid may be relatively low.

When high-frequency sounds such as hi-hats or certain synthesizers become prominent, the spectral centroid may increase.

This reflects a change in the sound's spectral balance.

### 10.3 Example: Speech Sounds

Consider the words:

- **Boom**
- **Hiss**

The sustained vowel and nasal sounds in *boom* generally contain stronger low-frequency components.

The /s/ sound in *hiss* contains substantial high-frequency noise.

As a result, the /s/ sound will often have a higher spectral centroid than the voiced sounds in *boom*.

### 10.4 Spectral Centroid in Speech Recognition

Spectral centroid can help distinguish sounds with different frequency characteristics.

It provides information about:

- Spectral brightness
- Voiced and unvoiced sound differences
- Changes in acoustic content

**Key takeaway:** Spectral centroid identifies the weighted center of a sound's frequency spectrum and is often associated with brightness.

---

## 11. Spectral Bandwidth

**Spectral bandwidth** measures how widely spectral energy or magnitude is distributed around a central frequency, often the spectral centroid.

In simpler terms, it describes how spread out the frequency content of a sound is.

### 11.1 Narrow Spectral Bandwidth

A narrow spectral bandwidth indicates that much of the signal's spectral content is concentrated within a relatively limited frequency range.

Examples may include:

- Pure tones
- Certain simple tonal sounds
- Sounds dominated by a narrow range of frequencies

### 11.2 Wide Spectral Bandwidth

A wide spectral bandwidth indicates that significant spectral content is distributed across a broader range of frequencies.

Examples may include:

- Broadband noise
- Complex sound mixtures
- Certain unvoiced speech sounds

### 11.3 Spectral Bandwidth in Speech Recognition

Spectral bandwidth helps describe differences in spectral distribution.

This information can contribute to distinguishing between tonal, noisy, and complex speech components.

**Key takeaway:** Spectral bandwidth measures how spread out a sound's frequency content is.

---

## 12. Spectral Contrast

**Spectral contrast** measures differences between spectral peaks and valleys within frequency bands.

It helps describe the variation between stronger and weaker spectral components.

### 12.1 Understanding Spectral Contrast

Imagine a mountain range.

- The peaks represent strong spectral components.
- The valleys represent weaker spectral components.

Spectral contrast measures how different the peaks are from the valleys.

A large difference indicates high spectral contrast.

A smaller difference indicates low spectral contrast.

### 12.2 High vs. Low Spectral Contrast

**High spectral contrast**

High contrast indicates a substantial difference between strong and weak spectral components within a frequency band.

**Low spectral contrast**

Low contrast indicates a smaller difference between the spectral peaks and valleys.

Spectral contrast provides information about spectral structure, but higher contrast does not automatically mean a sound is richer or more complex.

### 12.3 Spectral Contrast in Speech Recognition

Spectral contrast can help characterize differences between audio signals.

It provides information about the distribution and variation of spectral components.

This can support audio classification and feature-based machine learning approaches.

**Key takeaway:** Spectral contrast measures the differences between strong and weak spectral components within frequency bands.

---

# Part III: Time-Frequency-Domain Audio Features

## 13. Understanding Time-Frequency-Domain Features

Time-domain features describe how audio changes over time.

Frequency-domain features describe the frequencies present in a signal.

**Time-frequency-domain features** combine these perspectives.

They describe how a signal's frequency content changes over time.

This is particularly useful for speech because spoken sounds continuously change as we pronounce different phonemes, syllables, and words.

One important feature representation covered in this lesson is:

**Mel-Frequency Cepstral Coefficients (MFCCs)**

---

## 14. Mel-Frequency Cepstral Coefficients (MFCCs)

**Mel-Frequency Cepstral Coefficients**, commonly called **MFCCs**, are audio features that summarize the spectral characteristics of a sound.

They are widely associated with traditional speech recognition and audio classification systems.

MFCCs use the **Mel scale**, which approximates aspects of how humans perceive differences in sound frequency.

### 14.1 Understanding Human Hearing

Human hearing does not perceive equal differences in frequency as equally significant across the entire audible spectrum.

For example, our perception of frequency differences changes depending on whether the frequencies are low or high.

The Mel scale represents frequency using a perceptually motivated scale.

It provides a way to organize frequency information that more closely reflects human auditory perception than a uniformly spaced frequency scale.

### 14.2 Why Is the Mel Scale Useful?

Imagine listening to someone speak while other sounds are present.

Human hearing is particularly sensitive to certain frequency ranges, including frequencies important for understanding speech.

MFCCs use Mel-scaled frequency information to summarize characteristics of the audio spectrum.

This can make them useful for representing speech sounds.

However, MFCCs do not literally reproduce how the human ear works or automatically isolate speech from other sounds.

### 14.3 How MFCCs Represent Audio

MFCCs are generally extracted from short, overlapping frames of audio.

The process involves analyzing frequency information, applying Mel-scaled filters, and transforming the resulting values into cepstral coefficients.

These coefficients summarize aspects of the sound's spectral shape.

When calculated across successive frames, they describe how these characteristics evolve over time.

### 14.4 MFCCs in Speech Recognition

MFCCs help represent acoustic characteristics that distinguish speech sounds.

They have been widely used in systems that need to:

- Identify phonetic patterns
- Recognize spoken words
- Analyze speech characteristics
- Classify audio recordings

Modern deep learning models may use other representations, including log-Mel spectrograms or learned features, but MFCCs remain an important foundational concept.

**Key takeaway:** MFCCs summarize spectral characteristics using a perceptually motivated frequency scale and can represent how speech characteristics change over time.

---

## 15. Comparing the Three Audio Feature Categories

| Category | Features covered | Main purpose |
|---|---|---|
| Time-domain | ZCR, RMS Energy, Temporal Centroid, Amplitude Envelope | Analyze waveform behavior and changes over time |
| Frequency-domain | Spectral Centroid, Spectral Bandwidth, Spectral Contrast | Analyze frequency distribution and spectral characteristics |
| Time-frequency-domain | MFCCs | Represent spectral characteristics across successive audio frames |

Each category provides a different perspective on audio.

For example:

- Time-domain features can help identify changes in signal intensity.
- Frequency-domain features can help characterize tonal and spectral differences.
- Time-frequency-domain features can help describe how acoustic patterns evolve during speech.

Combining information from these domains can provide a more complete representation of an audio signal.

---

## 16. Key Takeaways

**Audio features** are measurable characteristics that help computers analyze and interpret sound.

**Time-domain features** describe waveform behavior over time.

**Zero-Crossing Rate** measures how frequently a signal crosses the zero-amplitude line.

**RMS Energy** measures effective signal amplitude.

**Temporal Centroid** identifies the balance point of a signal's energy distribution over time.

**Amplitude Envelope** describes how a sound's amplitude changes.

**Frequency-domain features** describe the spectral content of audio.

**Spectral Centroid** represents the weighted center of the frequency spectrum.

**Spectral Bandwidth** measures how widely spectral content is distributed.

**Spectral Contrast** measures differences between spectral peaks and valleys.

**Time-frequency-domain features** describe how spectral information changes over time.

**MFCCs** summarize spectral characteristics using Mel-scaled frequency information.

Understanding these concepts provides a foundation for speech recognition, audio processing, and machine learning applications.

---

## 17. What's Next?

In the next lesson, we'll explore the theoretical concepts behind **audio feature extraction**.

This will build on our understanding of time-domain, frequency-domain, and time-frequency-domain features and explain how useful information can be extracted from audio signals for machine learning applications.