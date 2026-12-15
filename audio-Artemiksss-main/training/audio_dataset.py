import os

import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset


class AudioDataset(Dataset):
    def __init__(self, annotations_file, audio_dir, transform=None, target_transform=None, fixed_duration=5.0):
        self.annotations = pd.read_csv(annotations_file)
        self.audio_dir = audio_dir
        self.transform = transform
        self.target_transform = target_transform
        self.fixed_duration = fixed_duration
        self.sample_rate = 22050
        class_counts = self.annotations['Genre'].value_counts()
        valid_genres = class_counts[class_counts >= 50].index
        self.annotations = self.annotations[self.annotations['Genre'].isin(valid_genres)].reset_index(drop=True)

        self.le = LabelEncoder()
        self.annotations['Genre'] = self.le.fit_transform(self.annotations['Genre'])

        self.target_length = int(self.fixed_duration * self.sample_rate)

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index: int):
        song_id = self.annotations.iloc[index, 0]
        genre = self.annotations.iloc[index, 1]
        audio_path = os.path.join(self.audio_dir, f"{song_id}.mp3")

        waveform, sample_rate = librosa.load(audio_path, sr=self.sample_rate)
        if len(waveform) < self.target_length:
            pad_length = self.target_length - len(waveform)
            waveform = np.pad(waveform, (0, pad_length), 'constant')
        else:
            waveform = waveform[:self.target_length]

        mel_spec = librosa.feature.melspectrogram(y=waveform, sr=sample_rate, n_mels=128, hop_length=512)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec_db = (mel_spec_db - np.mean(mel_spec_db)) / np.std(mel_spec_db)
        mel_spec_db = torch.tensor(mel_spec_db).float()

        return mel_spec_db, genre
