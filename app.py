import numpy as np
import streamlit as st
import os
import pandas as pd
import matplotlib.pyplot as plt
import librosa.display
from fingerprint import get_spectrogram, find_peaks,generate_hashes
from matcher import match_song, build_database

st.title("EE200 Audio Fingerprinting")

tab1, tab2, tab3 = st.tabs(["LIBRARY", "IDENTIFY", "BATCH"])

# ---------------- LIBRARY ----------------
with tab1:
    st.header("Song Library")

    songs = os.listdir("songs")

    for song in songs:
        st.write(song)
        st.audio(f"songs/{song}")

    if st.button("Index Library"):
        build_database("songs")
        st.success("Library indexed successfully.")

# ---------------- IDENTIFY ----------------

# ---------------- IDENTIFY ----------------
with tab2:
    st.header("Identify a Clip")

    uploaded = st.file_uploader(
        "Upload a query clip",
        type=["wav", "mp3", "flac", "ogg", "m4a"]
    )

    # Uploaded file mode
    if uploaded:
        temp_path = "temp_query.mp3"

        with open(temp_path, "wb") as f:
            f.write(uploaded.getbuffer())

        if st.button("Identify"):
            query = temp_path

            S, sr = get_spectrogram(query)

            st.subheader("Spectrogram")
            fig, ax = plt.subplots()
            librosa.display.specshow(
                librosa.amplitude_to_db(S, ref=np.max),
                sr=sr,
                x_axis="time",
                y_axis="hz",
                ax=ax
            )
            st.pyplot(fig)

 
            peaks = find_peaks(S)
            st.subheader("Constellation")
            fig, ax = plt.subplots()
            ax.scatter(
                [p[1] for p in peaks],
                [p[0] for p in peaks],
                s=5
            )
            st.pyplot(fig)
            hashes = generate_hashes(peaks)

            st.subheader("Fingerprint Hash Search")
            st.write("Total Peaks Found:", len(peaks))
            st.write("Total Hashes Generated:", len(hashes))
            st.write("Searching", len(hashes), "fingerprint hashes in database...")


 
            song, matches = match_song(query)
            if song:

                offsets = matches[song]

                counts = {}
                for offset in offsets:
                    counts[offset] = counts.get(offset, 0) + 1

                best_offset = max(counts, key=counts.get)
                alignment_peak = counts[best_offset]

                st.subheader("Alignment Peak")
                st.write(alignment_peak)

                time_location = best_offset / sr

                st.subheader("Where in the Song")
                st.write(round(time_location, 2), "seconds")

                st.subheader("Offset Histogram")
                fig, ax = plt.subplots(figsize=(10,4))
                ax.hist(offsets, bins=50)
                st.pyplot(fig)
                st.subheader("Matched Song")
                st.success(song.rsplit(".", 1)[0])
    


            else:
                st.error("No match found")
                st.subheader("Offset Histogram")



    # Sample mode
    query = None
    st.subheader("Try Sample Clips")

    for sample in os.listdir("samples"):
        col1, col2 = st.columns([4, 1])

        with col1:
            st.audio(f"samples/{sample}")

        with col2:
            if st.button("Try", key=sample):
                query = f"samples/{sample}"

    if query:
         S, sr = get_spectrogram(query)

         st.subheader("Spectrogram")
         fig, ax = plt.subplots(figsize=(12,4))
         librosa.display.specshow(
             librosa.amplitude_to_db(S, ref=np.max),
             sr=sr,
             x_axis="time",
             y_axis="hz",
             ax=ax
         )
         st.pyplot(fig)

         peaks = find_peaks(S)

         st.subheader("Constellation")
         fig, ax = plt.subplots(figsize=(12,6))
         ax.scatter(
            [p[1] for p in peaks],
            [p[0] for p in peaks],
            s=5
         )
         st.pyplot(fig)
         
         hashes = generate_hashes(peaks)

         st.subheader("Fingerprint Hash Search")
         st.write("Total Peaks Found:", len(peaks))
         st.write("Total Hashes Generated:", len(hashes))
         st.write("Searching", len(hashes), "fingerprint hashes in database...")
       
         song, matches = match_song(query)

         st.subheader("Offset Histogram")

         if song:
            fig, ax = plt.subplots(figsize=(10,4))
            ax.hist(matches[song], bins=50)
            st.pyplot(fig)

            st.success(f"Recognized Song: {song.rsplit('.',1)[0]}") 








# ---------------- BATCH ----------------
with tab3:
    st.header("Identify many clips at once")

    files = st.file_uploader(
        "Upload multiple query clips",
        accept_multiple_files=True
    )

    if files:
        st.write(f"{len(files)} files selected")

        if st.button("Run Batch"):

            results = []

            for f in files:
                song, _ = match_song(f)

                if song:
                    prediction = song.rsplit(".", 1)[0]
                else:
                    prediction = "none"

                results.append([f.name, prediction])

            df = pd.DataFrame(
                results,
                columns=["filename", "prediction"]
            )

            df.to_csv("results.csv", index=False)

            st.subheader("Results")
            st.dataframe(df)

            with open("results.csv", "rb") as f:
                st.download_button(
                    "Download results.csv",
                    f,
                    file_name="results.csv"
                )
