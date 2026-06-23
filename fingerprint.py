import librosa
import numpy as np
from scipy.ndimage import maximum_filter

def get_spectrogram(file):
    y, sr = librosa.load(file, sr=None )
    D = librosa.stft(y, n_fft=2048, hop_length=512)
    return np.abs(D), sr

def find_peaks(S):
    local_max = maximum_filter(S, size=20)
    peaks = np.where((S == local_max) & (S > 0.7*np.max(S)))
    return list(zip(peaks[0], peaks[1]))

def generate_hashes(peaks):
    hashes = []

    for i in range(len(peaks)):
        for j in range(1, 5):
            if i+j < len(peaks):
                f1, t1 = peaks[i]
                f2, t2 = peaks[i+j]
                dt = t2 - t1
                hashes.append(((f1, f2, dt), t1))

    return hashes
