import os
import music21 as m21

# env = m21.environment.Environment()
# env['musescoreDirectPNGPath'] = r'/home/esk99/.local/lib/python3.10/site-packages/music21'
# env['musicxmlPath'] = r'/home/esk99/.local/lib/python3.10/site-packages/music21j'

# Update KERN_DATASET_PATH as needed with the relative path of the desired dataset
KERN_DATASET_PATH = os.path.abspath('data-preprocessing/datasets/england')

"""
Helper function to load kern songs from the dataset.
"""
def load_kern_songs(dataset_path, debug = False):
  
  songs = []

  # iterate through all the files in the dataset and load them
  for path, subdirs, files in os.walk(dataset_path):
    for file in files:
      # filter out any metadata files with different extensionsS
      if file.endswith(".krn"):
        file_path = os.path.join(path, file)
        song = m21.converter.parse(file_path)
        songs.append(song)

  return songs



"""
A preprocess function which takes in the path of the dataset we wish to process.
"""
def preprocess(dataset_path):
  # pass
  # load the folk dataset
  print('Loading songs...')
  songs = load_kern_songs(dataset_path)
  print(f'Loaded {len(songs)} songs.')

  # filter out songs with odd note durations
  # transpose songs to Cmaj or Amin
  # encode the songs with music time series representation
  # save the songs to a text file

if __name__ == "__main__":
  songs = load_kern_songs(KERN_DATASET_PATH)

  # THESE LINES ARE BUGGY
  #song = songs[0]
  #song.show()

  print(f"Loaded {len(songs)} songs.")


