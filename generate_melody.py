import torch
import os
import numpy as np
import json
from data_preprocessing.preprocess import SEQ_LEN, MAP_PATH
from models.lstm import LSTM

MODEL_PATH = os.path.abspath('lstm_model.pth')  # Path where you save the PyTorch model after training


class MelodyGenerator:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        self.model = self.load_model(model_path)

        with open(MAP_PATH, "r") as fp:
            self._mappings = json.load(fp)

        self._start_symbols = ["/"] * SEQ_LEN

    def load_model(self, model_path):
        # not sure if this is how to load the trained model
        model = LSTM(num_layers=1, input_size=31, hidden_size=32, seq_length=SEQ_LEN, num_classes=31)
        model.load_state_dict(torch.load(model_path))
        model.eval()  
        return model

    def generate_melody(self, seed, num_steps, max_seq_len, temperature):
        # Add start symbols
        seed = seed.split()
        melody = seed
        seed = self._start_symbols + seed

        # Convert seed to int using mappings
        seed = [self._mappings[symbol] for symbol in seed]

        for _ in range(num_steps):
            # Limit seed length
            seed = seed[-max_seq_len:]

            # Convert to Torch tensor and add batch dimension
            seed_tensor = torch.tensor(seed, dtype=torch.long).unsqueeze(0)

            # Make prediction
            with torch.no_grad():
                output = self.model(seed_tensor)

            # Apply temperature and sample from the output distribution
            output_probs = torch.softmax(output / temperature, dim=-1)
            predicted_index = torch.multinomial(output_probs.squeeze(), num_samples=1)

            # Convert predicted index back to symbol using mappings
            predicted_symbol = [symbol for symbol, idx in self._mappings.items() if idx == predicted_index.item()][0]

            # Append predicted symbol to melody
            melody.append(predicted_symbol)

            # Update seed with the predicted symbol
            seed.append(self._mappings[predicted_symbol])

        return " ".join(melody)


    """
    Converts a melody into a MIDI file
    """
    def save_melody(self, melody, step_duration=0.25, format="midi", file_name="mel.mid"):

        # create a music21 stream
        stream = m21.stream.Stream()
        start_symbol = None
        step_counter = 1

        # parse all the symbols in the melody and create note/rest objects
        for i, symbol in enumerate(melody):
            # handle note/rest
            if symbol != "_" or i + 1 == len(melody):
                # ensure we're dealing with note/rest beyond the first one
                if start_symbol is not None:
                    quarter_length_duration = step_duration * step_counter  # 0.25 * 4 = 1
                    # handle rest
                    if start_symbol == "r":
                        m21_event = m21.note.Rest(quarterLength=quarter_length_duration)
                    # handle note
                    else:
                        m21_event = m21.note.Note(int(start_symbol), quarterLength=quarter_length_duration)
                    stream.append(m21_event)
                    # reset the step counter
                    step_counter = 1
                start_symbol = symbol
            # handle prolongation sign "_"
            else:
                step_counter += 1

        # write the m21 stream to a midi file
        stream.write(format, file_name)
    

if __name__ == "__main__":
    SEQUENCE_LENGTH = 64  # Set the appropriate sequence length value
    melody_generator = MelodyGenerator(MODEL_PATH)
    seed = "67 _ 67 _ 67 _ _ 65 64 _ 64 _ 64 _ _"
    seed2 = "67 _ _ _ _ _ 65 _ 64 _ 62 _ 60 _ _ _"
    melody = melody_generator.generate_melody(seed, 500, SEQUENCE_LENGTH, 0.3)
    print(melody)
    melody_generator.save_melody(melody)