# Evaluation Metrics: Word Error Rate (WER) and Character Error Rate (CER)

## 1. Introduction

**Word Error Rate (WER)** and **Character Error Rate (CER)** are two commonly used evaluation metrics for measuring the accuracy of speech recognition systems.

Both metrics compare a speech recognition system's generated transcription against a reference transcription containing the expected text.

They help us determine how accurately a system converts spoken language into written text.

The primary difference between them is the level at which errors are measured:

- **WER** measures errors at the word level.
- **CER** measures errors at the character level.

Lower error rates generally indicate more accurate transcriptions.

## 2. Word Error Rate (WER)

Word Error Rate measures the number of word-level errors in a generated transcription relative to the total number of words in the reference transcription.

WER considers three types of errors:

### Substitution Errors

A substitution occurs when the speech recognition system replaces a word from the reference transcription with an incorrect word.

**Example:**

- Reference: `The cat is sleeping`
- Prediction: `The bat is sleeping`

The word `cat` was incorrectly recognized as `bat`.

This counts as **one substitution error**.

### Insertion Errors

An insertion occurs when the speech recognition system adds a word that does not appear in the reference transcription.

**Example:**

- Reference: `The cat is sleeping`
- Prediction: `The small cat is sleeping`

The word `small` was added to the transcription.

This counts as **one insertion error**.

### Deletion Errors

A deletion occurs when the speech recognition system fails to include a word from the reference transcription.

**Example:**

- Reference: `The cat is sleeping`
- Prediction: `The cat sleeping`

The word `is` is missing.

This counts as **one deletion error**.

## 3. Calculating Word Error Rate

WER is calculated using the following formula:

\[
WER = \frac{S + D + I}{N} \times 100
\]

Where:

- **S** = Number of substitutions
- **D** = Number of deletions
- **I** = Number of insertions
- **N** = Total number of words in the reference transcription

### Example Calculation

Suppose we have the following transcriptions:

**Reference:** `The cat is sleeping on the sofa`

**Prediction:** `The bat is sleeping on sofa`

The errors are:

- Substitutions: 1 (`cat` → `bat`)
- Deletions: 1 (missing `the`)
- Insertions: 0
- Total reference words: 7

Applying the formula:

\[
WER = \frac{1 + 1 + 0}{7} \times 100
\]

\[
WER \approx 28.57\%
\]

The resulting Word Error Rate is approximately **28.57%**.

This means the number of word-level editing errors is equivalent to approximately 28.57% of the reference word count.

A lower WER generally indicates better transcription accuracy.

**Important:** WER is an error rate rather than a direct accuracy percentage. It can exceed 100% when the system produces many insertion errors.

## 4. Character Error Rate (CER)

Character Error Rate evaluates transcription accuracy at the individual character level rather than the word level.

Like WER, CER considers three types of errors:

- **Substitutions:** An incorrect character replaces the expected character.
- **Insertions:** An additional character appears in the generated transcription.
- **Deletions:** A character from the reference transcription is missing.

### Example

**Reference:** `cat`

**Prediction:** `bat`

The character `c` was replaced with `b`.

This counts as one character substitution.

CER can provide a more detailed view of transcription errors, particularly when a word is nearly correct but contains a small spelling difference.

## 5. Calculating Character Error Rate

CER uses a formula similar to WER:

\[
CER = \frac{S + D + I}{N} \times 100
\]

However, the variables represent character-level errors:

- **S** = Number of character substitutions
- **D** = Number of character deletions
- **I** = Number of character insertions
- **N** = Total number of characters in the reference transcription

### Example Calculation

**Reference:** `cat`

**Prediction:** `bat`

The errors are:

- Substitutions: 1
- Deletions: 0
- Insertions: 0
- Total reference characters: 3

Applying the formula:

\[
CER = \frac{1 + 0 + 0}{3} \times 100
\]

\[
CER \approx 33.33\%
\]

The Character Error Rate is approximately **33.33%**.

A lower CER indicates fewer character-level errors relative to the reference text.

Like WER, CER can exceed 100% when there are enough insertion errors.

## 6. Comparing WER and CER

| Feature | Word Error Rate (WER) | Character Error Rate (CER) |
|---|---|---|
| Evaluation level | Words | Characters |
| Error types | Substitutions, insertions, deletions | Substitutions, insertions, deletions |
| Main purpose | Evaluate word recognition accuracy | Evaluate character-level transcription accuracy |
| Lower score | Better | Better |
| Typical use | Speech-to-text evaluation | Detailed transcription and spelling evaluation |

Both metrics are useful because they evaluate different aspects of transcription quality.

For example, a transcription might contain a word with only one incorrect letter.

WER may count the entire word as incorrect, while CER identifies the smaller character-level difference.

**Note:** Text normalization affects both metrics. Differences in capitalization, punctuation, spacing, and other formatting can change the results depending on how the reference and prediction are processed. Consistent preprocessing is important when comparing models.

## 7. Using WER and CER in Machine Learning

WER and CER are valuable throughout the development and evaluation of speech recognition systems.

### During Model Development

These metrics help developers:

- Measure how accurately a model recognizes speech.
- Identify transcription errors.
- Compare different model architectures.
- Evaluate improvements after training or fine-tuning.
- Monitor performance on validation datasets.

### During Model Testing

After training, WER and CER can be calculated on a separate test dataset to evaluate how well the model performs on previously unseen audio.

This helps determine whether the model generalizes beyond its training data.

### After Deployment

WER and CER can also be used to monitor the performance of a deployed speech recognition system.

For example, developers may evaluate new audio samples to determine whether transcription quality changes over time.

However, calculating these metrics requires reference transcriptions against which the generated results can be compared.

## 8. Limitations of WER and CER

Although these metrics are widely used, they do not measure every aspect of transcription quality.

For example:

- They do not directly measure whether a transcription preserves the intended meaning.
- They do not fully capture punctuation quality or sentence readability.
- They may penalize small spelling differences even when the meaning remains clear.
- Their results depend on how the text is normalized before comparison.

Therefore, WER and CER should be considered alongside other evaluation methods when assessing overall speech recognition quality.

## 9. Applying WER and CER to Our Speech Recognition Project

In the previous lesson, `GoogleWebSpeech.py`, we used the Python `SpeechRecognition` library to transcribe an audio file using Google's web speech recognition service.

The transcription was generated using:

```python
transcribed_text = transcribe_audio(file_path)
```

However, generating a transcription does not automatically tell us how accurate it is.

To evaluate the transcription, we need:

1. A **reference transcription** containing the correct spoken words.
2. The **predicted transcription** generated by Google Web Speech.
3. An evaluation library, such as Python's `jiwer`, to calculate WER and CER.

By comparing the reference and predicted transcriptions, we can measure how accurately the speech recognition service identified the spoken words.

## 10. Key Takeaways

1. **Word Error Rate (WER)** measures transcription errors at the word level.
2. **Character Error Rate (CER)** measures transcription errors at the character level.
3. Both metrics consider substitutions, insertions, and deletions.
4. Lower WER and CER values generally indicate better transcription accuracy.
5. Both metrics can be used during model development, testing, and post-deployment evaluation.
6. Accurate reference transcriptions are necessary to calculate these metrics.
7. WER and CER provide complementary information about transcription quality.

## Next Lesson

In the following lesson, we'll use Python's `jiwer` library to calculate WER and CER for the transcription generated in `GoogleWebSpeech.py`.

This will allow us to evaluate the accuracy of our speech-to-text results using measurable error rates.