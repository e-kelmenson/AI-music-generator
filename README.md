# Genusic

Genusic is a semester-long AI practicum project that generates a **symbolic melody continuation** from a short seed. It represents music as note and rest events, predicts one event at a time with a PyTorch LSTM, and writes the result as a MIDI file.

The project began with a broader idea—generating full music from melodies or text prompts—but was narrowed to melody continuation to fit the available time and experience. The LSTM pipeline was trained and used to generate MIDI. The output was playable, though its musical quality and variety were limited.

> **Scope:** Genusic generates symbolic music (MIDI), not audio. Play the MIDI file with a MIDI player or synthesizer to hear it.

## How it works

1. **Preprocess symbolic scores.** `data_preprocessing/preprocess.py` loads Kern (`.krn`) scores with `music21`, filters unsupported note durations, and transposes major-key pieces toward C major and minor-key pieces toward A minor.
2. **Encode musical time.** Notes are represented by MIDI pitch numbers, rests by `r`, and sustained time steps by `_`. The time step is a sixteenth note (0.25 quarter lengths). Songs are separated by `/` symbols.
3. **Create prediction examples.** A sliding window of 64 symbols is used to predict the next symbol. Inputs are one-hot encoded for training.
4. **Train the LSTM.** `train.py` trains a single-layer LSTM with a 32-unit hidden state and a 31-symbol output vocabulary, using cross-entropy loss and Adam for 10 epochs. The saved weights are written to `lstm_model.pth`.
5. **Generate a continuation.** `generate_melody.py` loads a seed and the symbol mapping, samples next symbols autoregressively, then uses `music21` to export the sequence to MIDI.

## Data

Kern (`.krn`) source files are included under `data_preprocessing/datasets/`, organized into country folders and individual sets. The preprocessing script currently points to `data_preprocessing/datasets/germany/allerkbd`, which contains 110 `.krn` files in this repository. Preprocessing filters files with unsupported note durations, so not every source file necessarily becomes a training example.

The original workflow used one set at a time by changing `KERN_DATASET_PATH` in `data_preprocessing/preprocess.py`. My recollection is that I trained on roughly 100 files from one of the larger German sets. The checked-in processed data and the configured `allerkbd` path are consistent with a run on that set, but the repository does not record the exact training run or its metadata.

## Repository contents

- `data_preprocessing/datasets/` — included source Kern scores, organized by country and set.
- `data_preprocessing/processed-datasets/` — per-score encodings produced during preprocessing.
- `data_preprocessing/processed-final/file-dataset` and `map.json` — combined encoded sequence and symbol-to-index mapping used by training/generation.
- `train.py` — training entry point.
- `generate_melody.py` — loads a checkpoint and generates a MIDI continuation.
- `models/lstm.py` — LSTM model definition.
- `data_preprocessing/preprocess.py` — score loading, filtering, transposition, and encoding.
- `lstm_model.pth` — checkpoint included in this repository.
- `melody.mid` — example MIDI artifact included in this repository.

## Running the project

The original project did not include a dependency lockfile or setup guide. The scripts use Python packages including PyTorch, NumPy, Keras, and music21. Install compatible versions in a Python environment before running them.

From the repository root, preprocess the set configured by `KERN_DATASET_PATH` and train the model:

```bash
python data_preprocessing/preprocess.py
python train.py
```

To use another set, update `KERN_DATASET_PATH` in `data_preprocessing/preprocess.py` first. The preprocessing script rebuilds the processed encodings and symbol mapping for that set.

To generate a MIDI continuation from the included checkpoint and seed configured in the script:

```bash
python generate_melody.py
```

The generation script writes `melody.mid` in the current working directory, replacing that file if it already exists. Change the seed, number of generated steps, temperature, or output filename in the script to explore different outputs.

## Limitations and project status

- The model is a small prototype and generates melody continuations, not harmonies, full arrangements, text-conditioned music, or audio.
- Generated melodies can be repetitive or musically awkward. The project explored subjective evaluation, but this repository does not include evaluation results.
- Transformer and alternate recurrent-model experiments were exploratory and did not become complete, end-to-end alternatives.
- Training and generation use fixed vocabulary and shape assumptions in the scripts; changing the dataset may require corresponding code updates.

This repository documents the working prototype built for the course project. It is shared as a record of that implementation and its constraints, rather than as a polished music-generation system.
