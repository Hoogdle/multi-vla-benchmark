"""Reuse verified conversions of byte-identical videos under fixed ffmpeg options."""
import hashlib
from pathlib import Path
import subprocess

import av


class VerifiedVideoTranscoder:
    def __init__(self, options):
        self.options = tuple(options)
        self.cache = {}
        self.cache_hits = 0

    def convert(self, source, destination, expected_frames):
        source, destination = Path(source), Path(destination)
        digest = hashlib.sha256()
        with source.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        key = digest.digest()
        cached = self.cache.get(key)
        if cached is not None:
            path, frames = cached
            if frames != expected_frames:
                raise ValueError('identical video has inconsistent expected frame counts')
            destination.hardlink_to(path)
            self.cache_hits += 1
            return
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', str(source),
                        *self.options, str(destination)], check=True)
        with av.open(str(destination)) as video:
            frames = sum(1 for _ in video.decode(video=0))
        if frames != expected_frames:
            raise ValueError(f'video/frame mismatch: {destination}')
        self.cache[key] = (destination, frames)

    def report(self):
        return dict(reuse='sha256_identical_input_fixed_options',
                    unique_encodings=len(self.cache), reused_videos=self.cache_hits)
