import av
import numpy as np
import torch


def decode_audio_file(path: str) -> dict:
    """Decode the first audio stream in ``path`` to an AUDIO dict.

    Returns ``{"waveform": tensor, "sample_rate": int}`` with waveform
    shaped ``(1, channels, samples)`` in float32 planar format, at the
    source sample rate. Raises ValueError when the file has no audio
    stream or yields no audio samples.
    """
    with av.open(path, mode="r") as container:
        if not container.streams.audio:
            raise ValueError(f"Audio file has no audio stream: {path}")
        stream = container.streams.audio[0]
        sample_rate = stream.codec_context.sample_rate or stream.rate or 0
        if not sample_rate:
            raise ValueError(f"Audio file has no sample rate: {path}")
        resampler = av.audio.resampler.AudioResampler(format="fltp", layout=stream.codec_context.layout or "stereo", rate=sample_rate)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray())
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray())
    if not chunks:
        raise ValueError(f"Audio file has no audio samples: {path}")
    waveform = np.concatenate(chunks, axis=1)
    return {"waveform": torch.from_numpy(waveform).unsqueeze(0).to(dtype=torch.float32), "sample_rate": int(sample_rate)}
