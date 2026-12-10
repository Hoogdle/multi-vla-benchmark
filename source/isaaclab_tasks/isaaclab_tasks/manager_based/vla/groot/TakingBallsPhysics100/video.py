"""Duplicate each recorded RGB observation exactly twice on the 100 Hz clock."""
from fractions import Fraction
import hashlib
import os
from pathlib import Path

import av
import numpy as np
from PIL import Image


class DenseVideoWriter:
    def __init__(self):
        self.cache = {}
        self.records = []

    def convert(self, source, destination, source_frames):
        source, destination = Path(source), Path(destination)
        source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
        key = (source_digest, source_frames)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        if key in self.cache:
            previous, record = self.cache[key]
            if hashlib.sha256(previous.read_bytes()).hexdigest() != record['output_sha256']:
                raise ValueError('Cached verified video changed')
            os.link(previous, destination)
            self.records.append(dict(record, source=str(source), destination=str(destination), reused=True))
            return
        expected = hashlib.sha256()
        count = 0
        with av.open(str(source)) as original, av.open(str(destination), mode='w') as output:
            stream = output.add_stream('libx264', rate=100)
            stream.width, stream.height, stream.pix_fmt = 224, 224, 'yuv420p'
            stream.time_base = Fraction(1, 100)
            stream.options = {'crf':'0', 'preset':'fast', 'tune':'zerolatency', 'threads':'2'}
            for frame in original.decode(video=0):
                pixels = np.asarray(Image.fromarray(frame.to_ndarray(format='rgb24')).resize(
                    (224, 224), Image.Resampling.BILINEAR))
                resized = av.VideoFrame.from_ndarray(pixels, format='rgb24').reformat(format='yuv420p')
                content = resized.to_ndarray().tobytes()
                for substep in range(2):
                    resized.pts = 2*count+substep
                    resized.time_base = Fraction(1, 100)
                    expected.update(content)
                    for packet in stream.encode(resized):
                        output.mux(packet)
                count += 1
            for packet in stream.encode():
                output.mux(packet)
        if count != source_frames:
            raise ValueError(f'Source RGB/sample mismatch: {count} != {source_frames}')
        actual, decoded = hashlib.sha256(), 0
        with av.open(str(destination)) as output:
            for frame in output.decode(video=0):
                if abs(float(frame.pts*frame.time_base)-decoded/100) > 1e-8:
                    raise ValueError('Dense video timestamp mismatch')
                actual.update(frame.to_ndarray(format='yuv420p').tobytes())
                decoded += 1
        if decoded != 2*count or actual.digest() != expected.digest():
            raise ValueError('Decoded video does not preserve the prescribed observation order and duplicates')
        record = dict(source=str(source), destination=str(destination), source_sha256=source_digest,
                      output_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                      frames=decoded, source_frames=count, decoded_yuv_sha256=actual.hexdigest(),
                      exact_decoded_sequence=True, fps=100, resize='PIL_BILINEAR', reused=False)
        self.records.append(record)
        self.cache[key] = (destination, record)
