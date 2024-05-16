import os
import json
import music21 as m21
import keras
import numpy as np

# env = m21.environment.Environment()
# env['musescoreDirectPNGPath'] = r'/home/esk99/.local/lib/python3.10/site-packages/music21'
# env['musicxmlPath'] = r'/home/esk99/.local/lib/python3.10/site-packages/music21j'

# Update KERN_DATASET_PATH as needed with the relative path of the desired dataset
KERN_DATASET_PATH = os.path.abspath('data_preprocessing/datasets/germany/allerkbd')

SAVE_DIRECTORY = os.path.abspath('data_preprocessing/processed-datasets')

SINGLE_FILE_SAVE_DIR = os.path.abspath('data_preprocessing/processed-final/file-dataset')

MAP_PATH = os.path.abspath('data_preprocessing/processed-final/map.json')

SEQ_LEN = 64

# this constant sets which note/rest durations we will allow in our training set
ACCEPTABLE_DURATIONS = [
  0.25,   # 16th note
  0.5,    # 8th note
  0.75,   # dotted 8th note (8th + 16th)
  1.0,    # quarter note
  1.5,    # dotted quarter note
  2,      # half note
  3,      # 3 quarter notes
  4       # whole note
]

"""
Returns a list of valid kern songs loaded from [dataset_path].
"""
def load_kern_songs(dataset_path, debug = False):
  
  songs = []

  # iterate through all the files in the dataset and load them
  for path, _, files in os.walk(dataset_path):
    for file in files:
      # filter out any metadata files with different extensionsS
      if file.endswith(".krn"):
        file_path = os.path.join(path, file)
        song = m21.converter.parse(file_path)
        songs.append(song)

  return songs

"""
Returns [True] if [song] contains only valid note/rest durations.
Otherwise, returns [False].
Helper function which eliminates songs with unusual/rare musical patterns.
Input: [song] is a music21 object.
       [acceptable_durations] is a list of floats.
"""
def valid_durations(song, acceptable_durations):
  # analyze all notes and rests in the song one by one
 
  for note in song.flatten().notesAndRests:
    if note.duration.quarterLength not in acceptable_durations:
      return False
  return True

"""
Returns a transposed version of [song]. This is a helper function for
prepocessing our dataset so that all songs are in a common key.
If [song] is in a major key, it will be transposed to C major.
If [song] is in a minor key, it will be transposed to A minor.
Input: [song] is a music21 object.
"""
def transpose(song):
  # get the key of the song
  parts = song.getElementsByClass(m21.stream.Part)
  measures_part0 = parts[0].getElementsByClass(m21.stream.Measure)
  key = measures_part0[0][4]

  # estimate the key using music21 if not notated
  if not isinstance(key, m21.key.Key):
    key = song.analyze("key")

  # print(key)
  
  # get the interval for transposition
  if key.mode == "major":
    interval = m21.interval.Interval(key.tonic, m21.pitch.Pitch("C"))
  elif key.mode == "minor":
    interval = m21.interval.Interval(key.tonic, m21.pitch.Pitch("A"))

  # transpose song using interval
  transposed_song = song.transpose(interval)

  return transposed_song

"""
Returns [song] encoded with the music time series representation.
Input: [song] is a music21 object.
       [time_step] is the our sample rate for the music time series representation.
Example: For a note with pitch = 60 and duration = 1.0, it will be encoded
         as [60, "_", "_", "_"]
"""
def encode_song(song, time_step=0.25):

  encoded_song = []


  for event in song.flatten().notesAndRests:
    
    # handle notes
    if isinstance(event, m21.note.Note):
      symbol = event.pitch.midi
    
    # handle rests
    elif isinstance(event, m21.note.Rest):
      symbol = "r"

    # convert into time series notation
    steps = int(event.duration.quarterLength / time_step)
    for step in range(steps):
      if step == 0:
        encoded_song.append(symbol)
      else:
        encoded_song.append("_")
  
    # convert to string
  encoded_song = " ".join(map(str, encoded_song))

  return encoded_song
  

"""
A preprocess function which takes in the path of the dataset we wish to process.
"""
def preprocess(dataset_path):

  # load the dataset
  print('Loading songs...')
  songs = load_kern_songs(dataset_path)
  print(f'Loaded {len(songs)} songs.')

  for i, song in enumerate(songs):
    # filter out songs with non-standard note durations
    if not valid_durations(song, ACCEPTABLE_DURATIONS):
      continue

    # transpose songs to Cmaj or Amin
    song = transpose(song)

    # encode the songs with music time series representation
    encoded_song = encode_song(song)

    # save the songs to a text file
    save_path = os.path.join(SAVE_DIRECTORY, str(i))
    with open(save_path, "w") as fp:
      fp.write(encoded_song)


"""
Helper function that opens a file at [file_path] and returns the song it contains.
"""
def load(file_path):
  with open(file_path, "r") as fp:
    song = fp.read()
  return song


"""
Outputs a single file containing all processed songs from the dataset
loaded from [dataset_path]. Outputs to [file_dataset_path].
"""
def generate_single_file_dataset(dataset_path, file_dataset_path, seq_len):
  delimeter = "/ " * seq_len
  songs = ""

  # load encoded songs
  for path, _, files in os.walk(dataset_path):
    for file in files:
      file_path = os.path.join(path, file)
      song = load(file_path)
      songs = songs + song + " " + delimeter

  # remove the last space
  songs = songs[:-1]

  # save string that contains whole dataset
  with open(file_dataset_path, "w") as fp:
    fp.write(songs)

  return songs


"""
Returns a mapping of symbols to integers, so that we can input the dataset
into our model.
"""
def create_mapping(songs, map_path):

  mappings = {}

  # identify the set of symbols
  songs = songs.split()
  vocab = list(set(songs))

  # create mappings
  for i, symbol in enumerate(vocab):
    mappings[symbol] = i

  # save vocab to json file
  with open(map_path, "w") as fp:
    json.dump(mappings, fp, indent=4)


"""
Returns all of the songs in our dataset converted to int, so that they can be
fed as input to our model.
Input: [songs] is a string that contains all of the songs in our dataset.
"""
def convert_to_int(songs):

  int_songs = []

  # load mappings from json
  with open(MAP_PATH, "r") as fp:
    mappings = json.load(fp)

  # convert songs string to list
  songs = songs.split()

  # map songs to integers
  for symbol in songs:
    int_songs.append(mappings[symbol])
  
  return int_songs


"""
Generates training sequences from the songs in our dataset.
Each piece of training data will be a subsequence in the song along with 
the following element in the sequence. This will be used to train our model
to predict the next note given a sequence of music.
Example: If our sequence is [9, 3, 23, 4], and [seq_len] is 3,
         input = [9, 3, 23]
         next = [4].
"""
def generate_training_seq(seq_len):

  inputs = []
  targets = []

  # load songs
  songs = load(SINGLE_FILE_SAVE_DIR) # might switch this out depending on how many datasets we use
  int_songs = convert_to_int(songs)

  # generate training seqs
  num_seqs = len(int_songs) - seq_len
  for i in range(num_seqs):
    inputs.append(int_songs[i:i+seq_len])
    targets.append(int_songs[i+seq_len])

  # one-hot encoding
  vocab_size = len(set(int_songs))
  inputs = keras.utils.to_categorical(inputs, num_classes=vocab_size)

  targets = np.array(targets)

  return inputs, targets



def main():
  preprocess(KERN_DATASET_PATH)
  songs = generate_single_file_dataset(SAVE_DIRECTORY, SINGLE_FILE_SAVE_DIR, SEQ_LEN)
  create_mapping(songs, MAP_PATH)
  inputs, targets = generate_training_seq(SEQ_LEN)



if __name__ == "__main__":
  main()
  


