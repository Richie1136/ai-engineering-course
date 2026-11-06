# Time-Domain Feature Extraction

## 1. Introduction to Feature Extraction

**Feature extraction** is one of the most important processes in speech recognition because it transforms raw audio data into meaningful information that machines can analyze.

This process allows speech recognition systems to identify patterns in sound and use them to recognize spoken language.

Understanding feature extraction provides several benefits:

- Helps explain how speech recognition models process audio.
- Provides a foundation for choosing and customizing speech recognition tools.
- Helps improve accuracy and reliability.
- Supports fine-tuning and optimizing machine learning models.
- Builds knowledge useful for developing your own speech recognition systems.

Although many modern speech recognition models automatically learn or extract useful audio representations, understanding the underlying process helps explain what happens behind the scenes.

---

## 2. Understanding Time-Domain Feature Extraction

Feature extraction begins after an analog audio signal has been converted into digital data.

As discussed in the previous lessons, **analog-to-digital conversion** involves measuring a sound wave at regular intervals.

Each measurement is called a **sample**.

A sample represents the signal's amplitude at a particular moment.

Once the sound has been digitized, we can organize these samples into smaller groups for analysis.

This process is called **framing**.

---

## 3. Framing

**Framing** is the process of dividing a digital audio signal into smaller segments called frames.

Each frame contains a group of consecutive audio samples.

Rather than analyzing an entire recording at once, we can examine smaller sections to identify important characteristics.

### 3.1 Example of Framing

Suppose we have an audio recording containing hundreds of samples.

We could organize the samples into overlapping frames.

| Frame | Sample range |
|---|---|
| Frame 1 | 1–128 |
| Frame 2 | 65–192 |
| Frame 3 | 129–256 |
| Frame 4 | 193–320 |

In this example:

- Each frame contains 128 samples.
- Consecutive frames overlap by 64 samples.
- Each new frame begins 64 samples after the previous frame.

This overlap helps preserve information near frame boundaries.

### 3.2 Why Do We Need Framing?

An individual audio sample contains very little information about the overall sound.

By grouping samples into frames, we obtain enough information to analyze meaningful patterns.

These patterns may include:

- Changes in amplitude
- Signal energy
- Periodic behavior
- Speech activity
- Other temporal characteristics

### 3.3 Example: Reading a Book

Think of analyzing audio like reading a book.

A single letter provides very little context.

A word provides more information, but an entire sentence provides a clearer understanding of the meaning.

Similarly, a single audio sample contains limited information.

Grouping samples into frames provides more context, making it easier to identify meaningful audio patterns.

**Key takeaway:** Framing divides audio into manageable sections that contain enough information for feature analysis.

---

## 4. Feature Computation

After dividing the audio signal into frames, the next step is **feature computation**.

Feature computation involves calculating specific characteristics of each frame.

For time-domain feature extraction, these calculations focus on how the audio signal behaves over time.

### 4.1 Examples of Time-Domain Features

As discussed in `AudioFeatures.md`, common time-domain features include:

- **Zero-Crossing Rate (ZCR):** Measures how frequently a signal crosses the zero-amplitude line.
- **Root-Mean-Square (RMS) Energy:** Measures the effective amplitude of an audio signal.
- **Temporal Centroid:** Identifies the energy-weighted center of an audio signal over time.
- **Amplitude Envelope:** Describes how the signal's amplitude changes over time.

These features help describe different characteristics of an audio recording.

### 4.2 Computing Features for Each Frame

Suppose we divide an audio recording into multiple frames.

For each frame, we can calculate features such as RMS and ZCR.

For example:

| Frame | RMS | ZCR |
|---|---:|---:|
| Frame 1 | 0.12 | 0.05 |
| Frame 2 | 0.18 | 0.08 |
| Frame 3 | 0.25 | 0.11 |
| Frame 4 | 0.15 | 0.06 |

*These values are illustrative examples, not measurements from an actual recording.*

Each frame now has numerical values describing its characteristics.

These values can be used for further audio analysis or machine learning tasks.

---

## 5. Feature Aggregation

Once features have been calculated for each frame, we can combine the results to summarize the entire recording.

This process is called **feature aggregation**.

Aggregation uses statistical methods to produce a smaller set of values representing the audio signal.

### 5.1 Common Aggregation Methods

Two common methods are:

**Mean**

The mean calculates the average value of a feature across all frames.

**Median**

The median identifies the middle value when the feature measurements are arranged in order.

More advanced statistical methods can also be used.

### 5.2 Example of Feature Aggregation

Using the illustrative RMS values from the previous section:

- Frame 1: 0.12
- Frame 2: 0.18
- Frame 3: 0.25
- Frame 4: 0.15

We can calculate the mean RMS value:

\[
\text{Mean RMS} = \frac{0.12 + 0.18 + 0.25 + 0.15}{4}
\]

\[
\text{Mean RMS} = 0.175
\]

This value summarizes the effective amplitude measurements across the frames.

### 5.3 Why Is Feature Aggregation Useful?

Feature aggregation provides a compact summary of an audio recording.

Instead of storing every individual feature measurement, we can represent the recording using a smaller collection of statistics.

However, aggregation can remove information about when particular sounds occurred.

For tasks such as speech recognition, preserving the sequence of frame-level features is often important.

Therefore, not every speech recognition system aggregates all frame-level features into a single summary.

**Key takeaway:** Feature aggregation summarizes audio characteristics, while frame-level features preserve more detailed timing information.

---

## 6. Complete Time-Domain Feature Extraction Process

The overall process can be summarized in five steps.

### Step 1: Analog-to-Digital Conversion

Convert the original analog sound signal into digital audio samples.

### Step 2: Framing

Divide the digital audio into smaller, often overlapping frames.

### Step 3: Feature Computation

Calculate relevant time-domain features for each frame.

### Step 4: Feature Collection

Combine the calculated feature values into an organized representation of the recording.

### Step 5: Feature Aggregation (Optional)

Apply statistical methods such as mean or median to summarize the features when the application requires a recording-level representation.

### Process Overview

**Analog Audio → Digital Samples → Framing → Feature Computation → Frame-Level Features → Optional Aggregation**

This process transforms raw audio into meaningful numerical representations that can be analyzed by machine learning systems.

---

## 7. Key Takeaways

**Feature extraction** transforms raw audio data into measurable characteristics that computers can analyze.

**Sampling** converts an analog signal into a sequence of digital measurements.

**Framing** divides digital audio into smaller segments for analysis.

**Overlapping frames** help preserve information near frame boundaries.

**Feature computation** calculates characteristics such as RMS and ZCR for each frame.

**Feature aggregation** combines frame-level measurements into statistical summaries when appropriate.

Many modern speech recognition systems automatically extract or learn audio representations, but understanding traditional feature extraction remains valuable for working with audio and machine learning.

---

## 8. What's Next?

In the next lesson, we'll explore **frequency-domain feature extraction**.

While time-domain features describe how audio signals behave over time, frequency-domain features help us understand the different frequencies present in a sound.

This provides another important perspective on how speech recognition systems analyze audio.