"""Bound decoder threads and lifetime for this task's GR00T video reads."""
import numpy as np


def read_frames(video_path, timestamps):
    import av
    requested = np.asarray(timestamps, dtype=np.float64)
    if requested.ndim != 1 or not len(requested) or not np.isfinite(requested).all():
        raise ValueError('Expected finite nonempty video timestamps')
    frames, times = [], []
    with av.open(str(video_path), metadata_errors='ignore') as container:
        stream = container.streams.video[0]
        # PyAV's default AV1 thread count scales with host CPU count per reader.
        # Twelve concurrent data workers must not each create unbounded pools.
        stream.codec_context.thread_count = 1
        stream.codec_context.thread_type = 'SLICE'
        container.seek(int(max(0., requested.min()) / stream.time_base),
                       stream=stream, backward=True, any_frame=False)
        decoded = container.decode(stream)
        try:
            for frame in decoded:
                timestamp = float(frame.pts * frame.time_base)
                frames.append(frame.to_ndarray(format='rgb24'))
                times.append(timestamp)
                if timestamp >= requested.max(): break
        finally:
            decoded.close()
    if not frames: raise ValueError(f'No decoded frames: {video_path}')
    # Preserve the installed GR00T torchvision_av timestamp selection exactly.
    times = np.asarray(times)
    indices = np.maximum(np.searchsorted(times, requested, side='right') - 1, 0)
    return np.stack([frames[index] for index in indices])


def install_groot_reader():
    """Process-local adapter; the shared GR00T repository is never modified."""
    import gr00t.data.dataset as dataset
    original = dataset.get_frames_by_timestamps
    if getattr(original, '_coverobjects_bounded', False): return

    def bounded(video_path, timestamps, video_backend='decord', video_backend_kwargs=None):
        if video_backend == 'torchvision_av': return read_frames(video_path, timestamps)
        return original(video_path, timestamps, video_backend=video_backend,
                        video_backend_kwargs=video_backend_kwargs or {})

    bounded._coverobjects_bounded = True
    dataset.get_frames_by_timestamps = bounded
