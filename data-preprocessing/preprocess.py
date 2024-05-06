import os
import music21 as m21

"""
Helper function to load kern songs from the dataset.
"""
def load_kern_songs(dataset_path):
  # iterate through all the files in the dataset and load them
  for path, subdir, files in os.walk(dataset_path):
    for file in files:
      # filter out any metadata files with different extensionsS
      if file[-3:] == "krn":
        song = m21.converter.parse(os.path.join(path, file))



"""
A preprocess function which takes in the path of the dataset we wish to process.
"""
def preprocess(dataset_path):
  pass
  # load the folk dataset
  # filter out songs with odd note durations
  # transpose songs to Cmaj or Amin
  # encode the songs with music time series representation
  # save the songs to a text file

