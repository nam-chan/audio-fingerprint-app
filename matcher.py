import os
import pickle
import numpy as np
from fingerprint import *

def build_database(folder="songs"):
    db = {}

    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)

        S, _ = get_spectrogram(path)
        peaks = find_peaks(S)
        hashes = generate_hashes(peaks)

        for h, t in hashes:
            if h not in db:
                db[h] = []
            db[h].append((filename, t))

    with open("database.pkl", "wb") as f:
        pickle.dump(db, f)

def match_song(query_file):
    with open("database.pkl", "rb") as f:
        db = pickle.load(f)

    S, _ = get_spectrogram(query_file)
    peaks = find_peaks(S)
    hashes = generate_hashes(peaks)

    matches = {}

    for h, tq in hashes:
        if h in db:
            for song, td in db[h]:
                offset = td - tq
                if song not in matches:
                    matches[song] = []
                matches[song].append(offset)

    best_song = None
    best_score = 0

    for song in matches:
        offsets = matches[song]

        if len(offsets) == 0:
            continue

        counts = {}

        for offset in offsets:
            if offset not in counts:
                counts[offset] = 0
            counts[offset] += 1

        score = max(counts.values())

        if score > best_score:
            best_score = score
            best_song = song

    return best_song, matches
