import os
import pickle
import tempfile
import numpy as np
import librosa
from flask import Flask, request, jsonify, send_from_directory
from scipy.signal import correlate

# The model files and the page sit next to this file, wherever the app is started from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # largest upload, in bytes

weights = np.load(os.path.join(BASE_DIR, "model_weights.npy"), allow_pickle=True)

def relu(x): return np.maximum(0, x)
def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def conv1d_fast(x, W, b):
    n_filters = W.shape[2]
    kernel_size = W.shape[0]
    out_len = x.shape[0] - kernel_size + 1
    out = np.zeros((out_len, n_filters))
    for f in range(n_filters):
        for c in range(W.shape[1]):
            out[:, f] += correlate(x[:, c], W[:, c, f], mode='valid')
        out[:, f] += b[f]
    return out

def maxpool1d(x, pool=2):
    out_len = x.shape[0] // pool
    return x[:out_len*pool].reshape(out_len, pool, -1).max(axis=1)

def predict_numpy(features):
    x = features.reshape(-1, 1).astype(np.float32)
    x = relu(conv1d_fast(x, weights[0], weights[1]))
    x = maxpool1d(x)
    x = relu(conv1d_fast(x, weights[2], weights[3]))
    x = maxpool1d(x)
    x = x.flatten()
    x = relu(x @ weights[4] + weights[5])
    x = relu(x @ weights[6] + weights[7])
    x = softmax(x @ weights[8] + weights[9])
    return x

with open(os.path.join(BASE_DIR, "scaler.pkl"), "rb") as f: scaler = pickle.load(f)
with open(os.path.join(BASE_DIR, "encoder.pkl"), "rb") as f: encoder = pickle.load(f)

EMOTION_EMOJI = {
    "neutral": "😐", "calm": "😌", "happy": "😄", "sad": "😢",
    "angry": "😡", "fearful": "😨", "disgust": "🤢", "surprised": "😲"
}

class UnusableAudio(Exception):
    """The upload cannot be scored. The message is shown to the person."""

def preprocess_audio(file_path, duration=3, sr=22050):
    try:
        audio, sr = librosa.load(file_path, sr=sr, duration=duration)
    except Exception as e:
        raise UnusableAudio("This file could not be read as audio. Please try a .wav file.") from e
    # Without this check, silence gets a confident but meaningless emotion.
    if audio.size == 0 or np.max(np.abs(audio)) < 1e-4:
        raise UnusableAudio("No sound was found in the first 3 seconds of this recording.")
    audio, _ = librosa.effects.trim(audio)
    audio = librosa.util.normalize(audio)
    desired = sr * duration
    if len(audio) > desired:
        audio = audio[:desired]
    else:
        audio = np.pad(audio, (0, desired - len(audio)))
    return audio, sr

def extract_features(file_path):
    audio, sr = preprocess_audio(file_path)
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
    mel = np.mean(librosa.feature.melspectrogram(y=audio, sr=sr).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr).T, axis=0)
    return np.hstack((mfcc, mel, chroma))

@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")

@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "This file is too large. The limit is 25 MB."}), 413

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    ext = os.path.splitext(file.filename)[1].lower() or ".wav"
    # Each upload gets its own file, so two requests at the same time cannot mix.
    fd, tmp_path = tempfile.mkstemp(suffix=ext)
    os.close(fd)

    try:
        file.save(tmp_path)
        features = extract_features(tmp_path)
        features = scaler.transform([features])[0]
        probs = predict_numpy(features)
        top_idx = int(np.argmax(probs))
        top_label = encoder.classes_[top_idx]

        all_probs = [
            {
                "emotion": encoder.classes_[i],
                "emoji": EMOTION_EMOJI.get(encoder.classes_[i], ""),
                "score": round(float(probs[i]) * 100, 1)
            }
            for i in range(len(probs))
        ]
        all_probs.sort(key=lambda x: x["score"], reverse=True)

        return jsonify({
            "emotion": top_label,
            "emoji": EMOTION_EMOJI.get(top_label, ""),
            "confidence": round(float(probs[top_idx]) * 100, 1),
            "all": all_probs
        })
    except UnusableAudio as e:
        return jsonify({"error": str(e)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Something went wrong while analysing this file."}), 500
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    app.run(debug=True)