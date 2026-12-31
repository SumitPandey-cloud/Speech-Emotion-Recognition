# Speech Emotion Recognition

A web app that listens to a short voice recording and predicts the speaker's emotion. Built by [Sumit Pandey](https://github.com/SumitPandey-cloud), Symbiosis Institute of Technology (SIT), Pune.

Upload a `.wav` file and the app returns a score for each of eight emotions: angry, calm, disgust, fearful, happy, neutral, sad and surprised.

## How it works

1. **Prepare the audio.** The recording is loaded at 22,050 Hz, trimmed of silence, normalised, and cut or padded to 3 seconds.
2. **Extract features.** Librosa computes MFCC, mel spectrogram and chroma features, averaged over time into 180 numbers.
3. **Predict.** A convolutional neural network with two convolution layers and three dense layers scores each emotion.

The network runs on NumPy and SciPy alone, so the server doesn't need TensorFlow. This keeps memory use low enough for small hosting plans.

## Run it locally

You need Python 3.10.

```bash
git clone https://github.com/SumitPandey-cloud/Speech-Emotion-Recognition.git
cd Speech-Emotion-Recognition
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open <http://localhost:5000>.

## Run the tests

```bash
pip install pytest
python -m pytest
```

## API

`POST /predict` with the recording in a form field named `file`:

```bash
curl -F "file=@recording.wav" http://localhost:5000/predict
```

The response has the top emotion, its confidence as a percentage, and the score for every emotion:

```json
{
  "emotion": "sad",
  "emoji": "😢",
  "confidence": 87.5,
  "all": [{ "emotion": "sad", "emoji": "😢", "score": 87.5 }]
}
```

The numbers above only show the format.

If a recording can't be scored, the response is `{"error": "..."}` with status 400 (no file, unreadable or silent) or 413 (over 25 MB).

## Limitations

- Only the first 3 seconds of a recording are used.
- The app always picks one of the eight emotions, even for music or noise.
- Predictions are guesses about how a voice sounds. Don't use them to make decisions about people.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Flask server, audio processing and prediction |
| `static/index.html` | Upload page |
| `tests/test_app.py` | Tests for uploads and predictions |
| `model_weights.npy` | Trained network weights used by the app |
| `ser_weights.weights.h5` | The same project's weights in Keras format |
| `scaler.pkl`, `encoder.pkl` | Feature scaling and emotion labels |
