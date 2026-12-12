"""Tests for AssistantAsync bidirectional streaming client."""

import asyncio
from collections.abc import AsyncIterator, Coroutine
import contextlib
import struct
from typing import Any, TypeVar

import google.oauth2.credentials
import grpc
import grpc.aio
import pytest

from gassist_text import (
    AssistantAsync,
    AssistEvent,
    AudioOutEncoding,
    AudioOutEvent,
    DialogStateEvent,
    EndOfUtteranceEvent,
    MicrophoneMode,
    ScreenOutEvent,
    TranscriptEvent,
)
from google.assistant.embedded.v1alpha2 import embedded_assistant_pb2

from .fake_assistant import serve_streaming_async

_T = TypeVar("_T")

pytestmark = pytest.mark.usefixtures("insecure_channels")

PLAYING = embedded_assistant_pb2.ScreenOutConfig.PLAYING
SCREEN_MODE_UNSPECIFIED = embedded_assistant_pb2.ScreenOutConfig.SCREEN_MODE_UNSPECIFIED


def run(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run a coroutine to completion, so async tests need no extra plugin."""
    return asyncio.run(coro)


def _make_wav(pcm: bytes, *, extra_chunk: bytes = b"") -> bytes:
    """Build a RIFF/WAVE payload around raw 16 kHz mono 16-bit PCM."""
    fmt_body = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    data_chunk = b"data" + struct.pack("<I", len(pcm)) + pcm
    body = b"WAVE" + fmt_chunk + extra_chunk + data_chunk
    return b"RIFF" + struct.pack("<I", len(body)) + body


async def _chunks_from(items: list[bytes]) -> AsyncIterator[bytes]:
    """Yield a fixed list of audio byte chunks asynchronously."""
    for item in items:
        yield item


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"text_query": "hi", "audio_in": _chunks_from([b"\x01\x02"])},
        {"text_query": "hi", "audio_in_chunk_size": 0},
        {"text_query": "hi", "audio_in_chunk_size": 32001},
        {"text_query": "hi", "trailing_silence_max_sec": -0.1},
        {"text_query": "hi", "trailing_silence_max_sec": float("nan")},
        {"text_query": "hi", "trailing_silence_max_sec": float("inf")},
        {"text_query": "hi", "trailing_silence_max_sec": float("-inf")},
        {"audio_in": _chunks_from([b"\x01\x02"]), "audio_in_sample_rate": 0},
    ],
)
def test_assist_stream_validates_arguments(
    credentials: google.oauth2.credentials.Credentials,
    kwargs: dict[str, Any],
) -> None:
    """Test invalid argument combinations raise ValueError immediately."""
    assistant = AssistantAsync(credentials, api_endpoint="unused")
    with pytest.raises(ValueError):
        assistant.assist_stream(**kwargs)


def test_text_to_text_suppresses_audio_and_sends_valid_audio_out_config(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test text-to-text mode sends a valid audio_out_config and drops audio_out."""
    seen: list[embedded_assistant_pb2.AssistRequest] = []

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for req in requests:
            seen.append(req)
        yield embedded_assistant_pb2.AssistResponse(
            audio_out=embedded_assistant_pb2.AudioOut(audio_data=b"ignored-audio")
        )
        yield embedded_assistant_pb2.AssistResponse(
            screen_out=embedded_assistant_pb2.ScreenOut(data=b"<html>ignored</html>")
        )
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="It is 4.",
                conversation_state=b"state-1",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def scenario() -> list[AssistEvent]:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(
                credentials,
                device_model_id="my-model",
                device_id="my-device",
                api_endpoint=address,
            ) as assistant:
                return [
                    ev
                    async for ev in assistant.assist_stream(
                        language_code="de-DE",
                        text_query="2 plus 2",
                    )
                ]
        finally:
            await server.stop(None)

    events = run(scenario())
    assert events == [
        DialogStateEvent(
            text="It is 4.",
            conversation_state=b"state-1",
            microphone_mode=MicrophoneMode.CLOSE_MICROPHONE,
        )
    ]
    assert len(seen) == 1
    cfg = seen[0].config
    assert cfg.text_query == "2 plus 2"
    assert cfg.dialog_state_in.language_code == "de-DE"
    assert cfg.dialog_state_in.is_new_conversation is True
    assert cfg.dialog_state_in.conversation_state == b""
    assert cfg.device_config.device_model_id == "my-model"
    assert cfg.device_config.device_id == "my-device"
    assert cfg.screen_out_config.screen_mode == SCREEN_MODE_UNSPECIFIED
    # Server requires a non-unspecified audio_out_config even when audio_out_encoding=None.
    assert (
        cfg.audio_out_config.encoding
        != embedded_assistant_pb2.AudioOutConfig.ENCODING_UNSPECIFIED
    )
    assert cfg.audio_out_config.sample_rate_hertz > 0


@pytest.mark.parametrize(
    ("encoding", "expected_proto", "sample_rate"),
    [
        (
            AudioOutEncoding.LINEAR16,
            embedded_assistant_pb2.AudioOutConfig.LINEAR16,
            16000,
        ),
        (AudioOutEncoding.MP3, embedded_assistant_pb2.AudioOutConfig.MP3, 24000),
        (
            AudioOutEncoding.OPUS_IN_OGG,
            embedded_assistant_pb2.AudioOutConfig.OPUS_IN_OGG,
            24000,
        ),
    ],
)
def test_text_to_voice_streams_audio_and_display(
    credentials: google.oauth2.credentials.Credentials,
    encoding: AudioOutEncoding,
    expected_proto: embedded_assistant_pb2.AudioOutConfig.Encoding.ValueType,
    sample_rate: int,
) -> None:
    """Test text-to-voice mode requests the configured encoding and streams audio."""
    seen: list[embedded_assistant_pb2.AssistRequest] = []

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for req in requests:
            seen.append(req)
        yield embedded_assistant_pb2.AssistResponse(
            audio_out=embedded_assistant_pb2.AudioOut(audio_data=b"\x01\x02\x03\x04")
        )
        yield embedded_assistant_pb2.AssistResponse(
            audio_out=embedded_assistant_pb2.AudioOut(audio_data=b"\x05\x06")
        )
        yield embedded_assistant_pb2.AssistResponse(
            screen_out=embedded_assistant_pb2.ScreenOut(data=b"<html>hi</html>")
        )
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="Hello",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.MICROPHONE_MODE_UNSPECIFIED,
            )
        )

    async def scenario() -> list[AssistEvent]:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                return [
                    ev
                    async for ev in assistant.assist_stream(
                        text_query="hello",
                        audio_out_encoding=encoding,
                        audio_out_sample_rate=sample_rate,
                        volume_percentage=75,
                        display=True,
                    )
                ]
        finally:
            await server.stop(None)

    events = run(scenario())
    assert events == [
        AudioOutEvent(audio=b"\x01\x02\x03\x04"),
        AudioOutEvent(audio=b"\x05\x06"),
        ScreenOutEvent(html=b"<html>hi</html>"),
        DialogStateEvent(
            text="Hello",
            conversation_state=None,
            microphone_mode=MicrophoneMode.UNSPECIFIED,
        ),
    ]
    cfg = seen[0].config
    assert cfg.audio_out_config.encoding == expected_proto
    assert cfg.audio_out_config.sample_rate_hertz == sample_rate
    assert cfg.audio_out_config.volume_percentage == 75
    assert cfg.screen_out_config.screen_mode == PLAYING


def test_voice_to_voice_eou_stops_open_mic_and_half_closes(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test EOU immediately stops an infinite audio stream and half-closes the RPC."""
    received_frames: list[bytes] = []
    request_stream_closed = asyncio.Event()
    mic_cancelled = asyncio.Event()

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        first = await anext(requests)
        assert first.WhichOneof("type") == "config"
        assert (
            first.config.audio_in_config.encoding
            == embedded_assistant_pb2.AudioInConfig.LINEAR16
        )
        assert first.config.audio_in_config.sample_rate_hertz == 16000

        req = await anext(requests)
        received_frames.append(req.audio_in)
        yield embedded_assistant_pb2.AssistResponse(
            speech_results=[
                embedded_assistant_pb2.SpeechRecognitionResult(
                    transcript="what is", stability=0.9
                ),
                embedded_assistant_pb2.SpeechRecognitionResult(
                    transcript=" the time", stability=0.01
                ),
            ]
        )

        # Emit END_OF_UTTERANCE while the client's mic stream is still open.
        yield embedded_assistant_pb2.AssistResponse(
            event_type=embedded_assistant_pb2.AssistResponse.END_OF_UTTERANCE
        )

        # Wait for the client to half-close the request stream promptly.
        async for extra in requests:
            received_frames.append(extra.audio_in)
        request_stream_closed.set()

        yield embedded_assistant_pb2.AssistResponse(
            speech_results=[
                embedded_assistant_pb2.SpeechRecognitionResult(
                    transcript="what is the time", stability=1.0
                )
            ]
        )
        yield embedded_assistant_pb2.AssistResponse(
            audio_out=embedded_assistant_pb2.AudioOut(audio_data=b"\x10\x00\x20\x00")
        )
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="",
                conversation_state=b"conv-1",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.DIALOG_FOLLOW_ON,
            )
        )

    async def open_mic() -> AsyncIterator[bytes]:
        try:
            yield b"\xaa" * 3200
            # Keep mic open until cancelled by EOU.
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            mic_cancelled.set()
            raise

    async def scenario() -> list[AssistEvent]:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                return [
                    ev
                    async for ev in assistant.assist_stream(
                        audio_in=open_mic(),
                        audio_out_encoding=AudioOutEncoding.LINEAR16,
                    )
                ]
        finally:
            await server.stop(None)

    events = run(asyncio.wait_for(scenario(), timeout=5.0))
    assert request_stream_closed.is_set()
    assert mic_cancelled.is_set()
    assert received_frames == [b"\xaa" * 3200]
    assert events == [
        TranscriptEvent(text="what is the time", is_final=False),
        EndOfUtteranceEvent(),
        TranscriptEvent(text="what is the time", is_final=True),
        AudioOutEvent(audio=b"\x10\x00\x20\x00"),
        DialogStateEvent(
            text="",
            conversation_state=b"conv-1",
            microphone_mode=MicrophoneMode.DIALOG_FOLLOW_ON,
        ),
    ]


def test_voice_to_text_suppresses_audio_out(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test voice-to-text streams audio_in and drops audio_out when not requested."""

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        yield embedded_assistant_pb2.AssistResponse(
            event_type=embedded_assistant_pb2.AssistResponse.END_OF_UTTERANCE
        )
        yield embedded_assistant_pb2.AssistResponse(
            speech_results=[
                embedded_assistant_pb2.SpeechRecognitionResult(
                    transcript="turn on the lights", stability=1.0
                )
            ]
        )
        yield embedded_assistant_pb2.AssistResponse(
            audio_out=embedded_assistant_pb2.AudioOut(audio_data=b"dropped")
        )
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="Turning on the lights.",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def scenario() -> list[AssistEvent]:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                return [
                    ev
                    async for ev in assistant.assist_stream(
                        audio_in=_chunks_from([b"\x01\x02" * 100]),
                        trailing_silence_max_sec=0.0,
                    )
                ]
        finally:
            await server.stop(None)

    events = run(scenario())
    assert events == [
        EndOfUtteranceEvent(),
        TranscriptEvent(text="turn on the lights", is_final=True),
        DialogStateEvent(
            text="Turning on the lights.",
            conversation_state=None,
            microphone_mode=MicrophoneMode.CLOSE_MICROPHONE,
        ),
    ]


def test_audio_in_rechunking_coalesces_small_and_splits_oversized(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test small chunks are buffered, empty chunks skipped, and large chunks split."""
    received_sizes: list[int] = []
    received_payload = bytearray()

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for req in requests:
            if req.WhichOneof("type") == "audio_in":
                received_sizes.append(len(req.audio_in))
                received_payload.extend(req.audio_in)
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="ok",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    # 10x 320-byte chunks (3200 B), an empty chunk, an oversized 7000-byte chunk,
    # and a 500-byte remainder -> total 10700 B -> [3200, 3200, 3200, 1100].
    input_chunks = [b"\x11" * 320 for _ in range(10)] + [
        b"",
        b"\x22" * 7000,
        b"\x33" * 500,
    ]
    expected_payload = b"".join(input_chunks)

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                _ = [
                    ev
                    async for ev in assistant.assist_stream(
                        audio_in=_chunks_from(input_chunks),
                        audio_in_chunk_size=3200,
                        trailing_silence_max_sec=0.0,
                    )
                ]
        finally:
            await server.stop(None)

    run(scenario())
    assert received_sizes == [3200, 3200, 3200, 1100]
    assert bytes(received_payload) == expected_payload


def test_trailing_silence_padding_triggers_eou_and_stops_promptly(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test silence padding runs after audio_in exhaustion and stops on EOU."""
    received_frames: list[bytes] = []

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        silence_seen = 0
        async for req in requests:
            if req.WhichOneof("type") != "audio_in":
                continue
            received_frames.append(req.audio_in)
            if req.audio_in == b"\x00" * len(req.audio_in):
                silence_seen += 1
                if silence_seen == 2:
                    yield embedded_assistant_pb2.AssistResponse(
                        event_type=embedded_assistant_pb2.AssistResponse.END_OF_UTTERANCE
                    )
        yield embedded_assistant_pb2.AssistResponse(
            speech_results=[
                embedded_assistant_pb2.SpeechRecognitionResult(
                    transcript="truncated speech", stability=1.0
                )
            ]
        )
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="got it",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def scenario() -> list[AssistEvent]:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                return [
                    ev
                    async for ev in assistant.assist_stream(
                        audio_in=_chunks_from([b"\x7f\x00" * 1600]),
                        trailing_silence_max_sec=10.0,
                    )
                ]
        finally:
            await server.stop(None)

    # Must finish quickly (< 2s), well before trailing_silence_max_sec=10.0.
    events = run(asyncio.wait_for(scenario(), timeout=2.0))
    assert received_frames[0] == b"\x7f\x00" * 1600
    assert len(received_frames) >= 3
    assert all(frame == b"\x00" * 3200 for frame in received_frames[1:])
    assert events == [
        EndOfUtteranceEvent(),
        TranscriptEvent(text="truncated speech", is_final=True),
        DialogStateEvent(
            text="got it",
            conversation_state=None,
            microphone_mode=MicrophoneMode.CLOSE_MICROPHONE,
        ),
    ]


def test_trailing_silence_respects_max_duration_when_no_eou(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test silence padding stops at trailing_silence_max_sec and half-closes."""
    silence_bytes = 0

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        nonlocal silence_bytes
        async for req in requests:
            if req.WhichOneof("type") == "audio_in" and req.audio_in == b"\x00" * len(
                req.audio_in
            ):
                silence_bytes += len(req.audio_in)
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def scenario() -> list[AssistEvent]:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                return [
                    ev
                    async for ev in assistant.assist_stream(
                        audio_in=_chunks_from([]),
                        trailing_silence_max_sec=0.25,
                    )
                ]
        finally:
            await server.stop(None)

    events = run(asyncio.wait_for(scenario(), timeout=2.0))
    # 0.25s @ 16 kHz * 2 bytes/sample = 8000 bytes.
    assert silence_bytes == 8000
    assert events == [
        DialogStateEvent(
            text="",
            conversation_state=None,
            microphone_mode=MicrophoneMode.CLOSE_MICROPHONE,
        )
    ]


@pytest.mark.parametrize(
    ("chunks", "expected_pcm"),
    [
        pytest.param(
            [b"\x07\x00\xfb\xff", b"\x10\x00\x20\x00"],
            b"\x07\x00\xfb\xff\x10\x00\x20\x00",
            id="raw_pcm_passthrough",
        ),
        pytest.param(
            [_make_wav(b"\x11\x22\x33\x44"), b"\x55\x66"],
            b"\x11\x22\x33\x44\x55\x66",
            id="standard_44_byte_wav",
        ),
        pytest.param(
            [
                _make_wav(
                    b"\xaa\xbb",
                    extra_chunk=b"LIST" + struct.pack("<I", 4) + b"info",
                )
            ],
            b"\xaa\xbb",
            id="extended_wav_with_list_chunk",
        ),
        pytest.param(
            [
                _make_wav(
                    b"\xcc\xdd\xee\xff",
                    # 5-byte JUNK body + 1 RIFF word-alignment pad byte.
                    extra_chunk=b"JUNK" + struct.pack("<I", 5) + b"12345\x00",
                )
            ],
            b"\xcc\xdd\xee\xff",
            id="extended_wav_with_odd_sized_junk_chunk",
        ),
        pytest.param(
            [
                _make_wav(b"\xde\xad\xbe\xef")[:10],
                _make_wav(b"\xde\xad\xbe\xef")[10:44],
                _make_wav(b"\xde\xad\xbe\xef")[44:],
            ],
            b"\xde\xad\xbe\xef",
            id="split_wav_header",
        ),
        pytest.param(
            [b"RI", b"\x00\x01"],
            b"RI\x00\x01",
            id="non_wav_starting_with_RI",
        ),
        pytest.param(
            [b"RI"],
            b"RI",
            id="tiny_stream_starting_with_RI_flushed_at_eof",
        ),
        pytest.param(
            [b"RIFF\x04\x00\x00\x00AVI \x01\x02"],
            b"RIFF\x04\x00\x00\x00AVI \x01\x02",
            id="riff_non_wave_passthrough",
        ),
        pytest.param(
            [b"RIFF\xff\x00\x00\x00WAVEjunk" + struct.pack("<I", 99999) + b"\x01\x02"],
            b"RIFF\xff\x00\x00\x00WAVEjunk" + struct.pack("<I", 99999) + b"\x01\x02",
            id="oversized_wav_subchunk_passthrough",
        ),
    ],
)
def test_linear16_strips_wav_header_defensively(
    credentials: google.oauth2.credentials.Credentials,
    chunks: list[bytes],
    expected_pcm: bytes,
) -> None:
    """Test LINEAR16 output strips RIFF/WAVE headers while passing raw PCM through."""

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        for chunk in chunks:
            yield embedded_assistant_pb2.AssistResponse(
                audio_out=embedded_assistant_pb2.AudioOut(audio_data=chunk)
            )

    async def scenario() -> bytes:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                out = [
                    ev.audio
                    async for ev in assistant.assist_stream(
                        text_query="hi",
                        audio_out_encoding=AudioOutEncoding.LINEAR16,
                    )
                    if isinstance(ev, AudioOutEvent)
                ]
                return b"".join(out)
        finally:
            await server.stop(None)

    assert run(scenario()) == expected_pcm


def test_mp3_does_not_strip_wav_header(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test WAV header stripping only applies to LINEAR16, not MP3/OPUS_IN_OGG."""
    wav_like = _make_wav(b"\x01\x02\x03\x04")

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        yield embedded_assistant_pb2.AssistResponse(
            audio_out=embedded_assistant_pb2.AudioOut(audio_data=wav_like)
        )

    async def scenario() -> bytes:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                return b"".join(
                    [
                        ev.audio
                        async for ev in assistant.assist_stream(
                            text_query="hi",
                            audio_out_encoding=AudioOutEncoding.MP3,
                        )
                        if isinstance(ev, AudioOutEvent)
                    ]
                )
        finally:
            await server.stop(None)

    assert run(scenario()) == wav_like


def test_text_service_error_is_raised(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test a gRPC error on text-only assist_stream surfaces RpcError."""

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        if context.cancelled():
            yield embedded_assistant_pb2.AssistResponse()
        await context.abort(grpc.StatusCode.UNAUTHENTICATED, "bad token")

    async def scenario() -> grpc.StatusCode:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                with pytest.raises(grpc.RpcError) as exc:
                    async for _ in assistant.assist_stream(text_query="hi"):
                        pass
                return exc.value.code()
        finally:
            await server.stop(None)

    assert run(scenario()) == grpc.StatusCode.UNAUTHENTICATED


def test_multi_turn_conversation_state_and_follow_on(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test conversation_state and is_new_conversation across turns."""
    dialog_states_in: list[embedded_assistant_pb2.DialogStateIn] = []
    turn = 0

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        nonlocal turn
        turn += 1
        async for req in requests:
            if req.WhichOneof("type") == "config":
                dialog_states_in.append(req.config.dialog_state_in)
        if turn == 1:
            yield embedded_assistant_pb2.AssistResponse(
                dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                    supplemental_display_text="What do you want to add?",
                    conversation_state=b"state-turn-1",
                    microphone_mode=embedded_assistant_pb2.DialogStateOut.DIALOG_FOLLOW_ON,
                )
            )
        else:
            yield embedded_assistant_pb2.AssistResponse(
                dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                    supplemental_display_text="No problem",
                    conversation_state=b"state-turn-2",
                    microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
                )
            )

    async def scenario() -> tuple[list[AssistEvent], list[AssistEvent]]:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                ev1 = [
                    ev
                    async for ev in assistant.assist_stream(
                        text_query="add to my shopping list"
                    )
                ]
                state1 = next(
                    ev.conversation_state
                    for ev in ev1
                    if isinstance(ev, DialogStateEvent)
                )
                ev2 = [
                    ev
                    async for ev in assistant.assist_stream(
                        text_query="cancel",
                        conversation_state=state1,
                    )
                ]
                return ev1, ev2
        finally:
            await server.stop(None)

    ev1, ev2 = run(scenario())
    assert ev1 == [
        DialogStateEvent(
            text="What do you want to add?",
            conversation_state=b"state-turn-1",
            microphone_mode=MicrophoneMode.DIALOG_FOLLOW_ON,
        )
    ]
    assert ev2 == [
        DialogStateEvent(
            text="No problem",
            conversation_state=b"state-turn-2",
            microphone_mode=MicrophoneMode.CLOSE_MICROPHONE,
        )
    ]
    assert dialog_states_in[0].is_new_conversation is True
    assert dialog_states_in[0].conversation_state == b""
    assert dialog_states_in[1].is_new_conversation is False
    assert dialog_states_in[1].conversation_state == b"state-turn-1"


def test_sender_error_propagates_without_hanging(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test an error in audio_in cancels the RPC and propagates immediately."""

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        # Wait indefinitely for client audio, as the real server does before EOU.
        async for _ in requests:
            pass
        empty: tuple[embedded_assistant_pb2.AssistResponse, ...] = ()
        for resp in empty:
            yield resp

    async def failing_audio() -> AsyncIterator[bytes]:
        yield b"\x01\x02" * 1600
        await asyncio.sleep(0.02)
        raise RuntimeError("mic disconnected")

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                with pytest.raises(RuntimeError, match="mic disconnected"):
                    async for _ in assistant.assist_stream(audio_in=failing_audio()):
                        pass
        finally:
            await server.stop(None)

    run(asyncio.wait_for(scenario(), timeout=5.0))


def test_service_error_during_audio_stream_cancels_sender(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test a gRPC abort from the server surfaces RpcError and cancels audio_in."""
    mic_cancelled = asyncio.Event()

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        # Consume config + first audio frame so abort runs while mic sleeps.
        await anext(requests)
        await anext(requests)
        if context.cancelled():
            yield embedded_assistant_pb2.AssistResponse()
        await context.abort(grpc.StatusCode.PERMISSION_DENIED, "denied")

    async def endless_mic() -> AsyncIterator[bytes]:
        try:
            while True:
                yield b"\x00" * 3200
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            mic_cancelled.set()
            raise

    async def scenario() -> grpc.StatusCode:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                with pytest.raises(grpc.RpcError) as exc:
                    async for _ in assistant.assist_stream(audio_in=endless_mic()):
                        pass
                return exc.value.code()
        finally:
            await server.stop(None)

    assert (
        run(asyncio.wait_for(scenario(), timeout=5.0))
        == grpc.StatusCode.PERMISSION_DENIED
    )
    assert mic_cancelled.is_set()


def test_early_consumer_close_cancels_sender_and_call(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test breaking out of assist_stream early cleans up sender and RPC."""
    mic_cancelled = asyncio.Event()

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        await anext(requests)
        await anext(requests)
        yield embedded_assistant_pb2.AssistResponse(
            audio_out=embedded_assistant_pb2.AudioOut(audio_data=b"chunk-1")
        )
        yield embedded_assistant_pb2.AssistResponse(
            audio_out=embedded_assistant_pb2.AudioOut(audio_data=b"chunk-2")
        )
        await asyncio.Event().wait()

    async def endless_mic() -> AsyncIterator[bytes]:
        try:
            while True:
                yield b"\x01" * 3200
                await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            mic_cancelled.set()
            raise

    async def scenario() -> AssistEvent | None:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                first_event: AssistEvent | None = None
                async with contextlib.aclosing(
                    assistant.assist_stream(
                        audio_in=endless_mic(),
                        audio_out_encoding=AudioOutEncoding.LINEAR16,
                    )
                ) as stream:
                    async for ev in stream:
                        first_event = ev
                        break
                return first_event
        finally:
            await server.stop(None)

    assert run(asyncio.wait_for(scenario(), timeout=5.0)) == AudioOutEvent(
        audio=b"chunk-1"
    )
    assert mic_cancelled.is_set()


def test_outer_task_cancellation_cleans_up_sender_and_call(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test cancelling the task consuming assist_stream cleans up sender and call."""
    mic_cancelled = asyncio.Event()
    first_chunk_sent = asyncio.Event()

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        empty: tuple[embedded_assistant_pb2.AssistResponse, ...] = ()
        for resp in empty:
            yield resp

    async def endless_mic() -> AsyncIterator[bytes]:
        try:
            yield b"\x01" * 3200
            first_chunk_sent.set()
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            mic_cancelled.set()
            raise

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:

                async def consume() -> None:
                    async for _ in assistant.assist_stream(audio_in=endless_mic()):
                        pass

                task = asyncio.create_task(consume())
                await first_chunk_sent.wait()
                await asyncio.sleep(0.02)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        finally:
            await server.stop(None)

    run(asyncio.wait_for(scenario(), timeout=5.0))
    assert mic_cancelled.is_set()


def test_concurrent_streams_share_one_channel_and_isolate_state(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test concurrent assist_stream calls share one channel without state bleed."""

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        req = await anext(requests)
        async for _ in requests:
            pass
        lang = req.config.dialog_state_in.language_code
        query = req.config.text_query
        await asyncio.sleep(0.02)
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text=f"{lang}:{query}",
                conversation_state=f"state-{query}".encode(),
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def scenario() -> tuple[list[str], bool]:
        server, address = await serve_streaming_async(handler)
        assistant = AssistantAsync(credentials, api_endpoint=address)
        try:

            async def one(lang: str, query: str) -> str:
                events = [
                    ev
                    async for ev in assistant.assist_stream(
                        language_code=lang, text_query=query
                    )
                ]
                dso = next(ev for ev in events if isinstance(ev, DialogStateEvent))
                return dso.text

            async with assistant:
                results = list(
                    await asyncio.gather(
                        one("en-US", "q1"),
                        one("fr-FR", "q2"),
                        one("de-DE", "q3"),
                    )
                )
                ch1 = assistant._channel
                await one("es-ES", "q4")
                same_channel = assistant._channel is ch1 and ch1 is not None
            return results, same_channel
        finally:
            await server.stop(None)

    results, same_channel = run(scenario())
    assert results == ["en-US:q1", "fr-FR:q2", "de-DE:q3"]
    assert same_channel is True


def test_channel_lifecycle_and_lazy_loop_binding(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test AssistantAsync can be constructed outside a loop and closed idempotently."""
    assistant = AssistantAsync(credentials, api_endpoint="unused")

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="ok",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def scenario() -> None:
        await assistant.close()
        server, address = await serve_streaming_async(handler)
        assistant._api_endpoint = address
        try:
            async with assistant:
                events = [ev async for ev in assistant.assist_stream(text_query="hi")]
                assert len(events) == 1
            assert assistant._channel is None
            await assistant.close()
        finally:
            await server.stop(None)

    run(scenario())


def test_eou_during_continuous_burst_writes_does_not_cancel_rpc(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test EOU arriving mid-write finishes cleanly without cancelling the RPC."""

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        # Read config + a few audio frames, then emit EOU while client keeps writing.
        await anext(requests)
        for _ in range(3):
            await anext(requests)
        yield embedded_assistant_pb2.AssistResponse(
            event_type=embedded_assistant_pb2.AssistResponse.END_OF_UTTERANCE
        )
        async for _ in requests:
            pass
        yield embedded_assistant_pb2.AssistResponse(
            speech_results=[
                embedded_assistant_pb2.SpeechRecognitionResult(
                    transcript="hello", stability=1.0
                )
            ]
        )
        yield embedded_assistant_pb2.AssistResponse(
            audio_out=embedded_assistant_pb2.AudioOut(audio_data=b"\x01\x02\x03\x04")
        )
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="hi",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def burst_mic() -> AsyncIterator[bytes]:
        for _ in range(500):
            yield b"\x11" * 3200
            await asyncio.sleep(0)

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                for _ in range(10):
                    events = [
                        ev
                        async for ev in assistant.assist_stream(
                            audio_in=burst_mic(),
                            audio_out_encoding=AudioOutEncoding.LINEAR16,
                        )
                    ]
                    assert events == [
                        EndOfUtteranceEvent(),
                        TranscriptEvent(text="hello", is_final=True),
                        AudioOutEvent(audio=b"\x01\x02\x03\x04"),
                        DialogStateEvent(
                            text="hi",
                            conversation_state=None,
                            microphone_mode=MicrophoneMode.CLOSE_MICROPHONE,
                        ),
                    ]
        finally:
            await server.stop(None)

    run(asyncio.wait_for(scenario(), timeout=10.0))


def test_server_clean_close_without_eou_and_slow_consumer(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test server finishing cleanly without EOU while mic writes does not raise."""

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        await anext(requests)
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="done",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def fast_mic() -> AsyncIterator[bytes]:
        while True:
            yield b"\x22" * 3200
            await asyncio.sleep(0.002)

    async def scenario() -> list[AssistEvent]:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                events: list[AssistEvent] = []
                async for ev in assistant.assist_stream(audio_in=fast_mic()):
                    events.append(ev)
                    await asyncio.sleep(0.05)
                return events
        finally:
            await server.stop(None)

    assert run(asyncio.wait_for(scenario(), timeout=5.0)) == [
        DialogStateEvent(
            text="done",
            conversation_state=None,
            microphone_mode=MicrophoneMode.CLOSE_MICROPHONE,
        )
    ]


def test_server_abort_while_mic_writes_fast_preserves_rpc_error(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test fast audio writes do not mask server AioRpcError with InvalidStateError."""

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        await anext(requests)
        if context.cancelled():
            yield embedded_assistant_pb2.AssistResponse()
        await context.abort(grpc.StatusCode.PERMISSION_DENIED, "denied")

    async def fast_mic() -> AsyncIterator[bytes]:
        while True:
            yield b"\x33" * 3200
            await asyncio.sleep(0)

    async def scenario() -> grpc.StatusCode:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                with pytest.raises(grpc.RpcError) as exc:
                    async for _ in assistant.assist_stream(audio_in=fast_mic()):
                        pass
                return exc.value.code()
        finally:
            await server.stop(None)

    # Under continuous write flooding on localhost, grpcio C-core may surface
    # INTERNAL if send_serialized_message races with RST_STREAM; in all cases
    # RpcError must propagate rather than asyncio.InvalidStateError.
    assert run(asyncio.wait_for(scenario(), timeout=5.0)) in (
        grpc.StatusCode.PERMISSION_DENIED,
        grpc.StatusCode.INTERNAL,
    )


def test_channel_close_mid_audio_stream_does_not_raise_invalid_state(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test closing the client mid-stream does not leak asyncio.InvalidStateError."""
    started = asyncio.Event()

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        await anext(requests)
        started.set()
        async for _ in requests:
            pass
        empty: tuple[embedded_assistant_pb2.AssistResponse, ...] = ()
        for resp in empty:
            yield resp

    async def fast_mic() -> AsyncIterator[bytes]:
        while True:
            yield b"\x44" * 3200
            await asyncio.sleep(0.005)

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        assistant = AssistantAsync(credentials, api_endpoint=address)
        try:

            async def consume() -> None:
                async for _ in assistant.assist_stream(audio_in=fast_mic()):
                    pass

            task = asyncio.create_task(consume())
            await started.wait()
            await asyncio.sleep(0.02)
            await assistant.close()
            with pytest.raises((grpc.RpcError, asyncio.CancelledError)):
                await task
        finally:
            await assistant.close()
            await server.stop(None)

    run(asyncio.wait_for(scenario(), timeout=5.0))


def test_outer_cancel_during_stop_on_eou_preserves_cancellation(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test cancelling the consumer while stop_on_eou awaits mic cleanup cancels it."""
    cleanup_started = asyncio.Event()
    yielded: list[AssistEvent] = []

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        await anext(requests)
        await anext(requests)
        yield embedded_assistant_pb2.AssistResponse(
            event_type=embedded_assistant_pb2.AssistResponse.END_OF_UTTERANCE
        )
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="should not be yielded",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def slow_cleanup_mic() -> AsyncIterator[bytes]:
        try:
            yield b"\x55" * 3200
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cleanup_started.set()
            await asyncio.sleep(0.2)
            raise

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:

                async def consume() -> None:
                    async for ev in assistant.assist_stream(
                        audio_in=slow_cleanup_mic()
                    ):
                        yielded.append(ev)

                task = asyncio.create_task(consume())
                await cleanup_started.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        finally:
            await server.stop(None)

    run(asyncio.wait_for(scenario(), timeout=5.0))
    assert yielded == []


def test_mic_cleanup_error_does_not_mask_outer_cancel_or_rpc_error(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test an error raised during audio_in cleanup never masks outer cancel or RpcError."""
    first_sent = asyncio.Event()

    async def hang_handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        empty: tuple[embedded_assistant_pb2.AssistResponse, ...] = ()
        for resp in empty:
            yield resp

    async def abort_handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        await anext(requests)
        await anext(requests)
        if context.cancelled():
            yield embedded_assistant_pb2.AssistResponse()
        await context.abort(grpc.StatusCode.UNAVAILABLE, "boom")

    async def bad_cleanup_mic() -> AsyncIterator[bytes]:
        try:
            yield b"\x66" * 3200
            first_sent.set()
            await asyncio.Event().wait()
        finally:
            raise RuntimeError("cleanup exploded")

    async def scenario() -> None:
        # 1. Outer cancel must not be masked by cleanup RuntimeError.
        server, address = await serve_streaming_async(hang_handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:

                async def consume() -> None:
                    async for _ in assistant.assist_stream(audio_in=bad_cleanup_mic()):
                        pass

                task = asyncio.create_task(consume())
                await first_sent.wait()
                await asyncio.sleep(0.02)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        finally:
            await server.stop(None)

        # 2. Server RpcError must not be masked by cleanup RuntimeError.
        first_sent.clear()
        server2, address2 = await serve_streaming_async(abort_handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address2) as assistant:
                with pytest.raises(grpc.RpcError) as exc:
                    async for _ in assistant.assist_stream(audio_in=bad_cleanup_mic()):
                        pass
                assert exc.value.code() == grpc.StatusCode.UNAVAILABLE
        finally:
            await server2.stop(None)

    run(asyncio.wait_for(scenario(), timeout=5.0))


def test_internal_cancelled_error_from_audio_in_does_not_hang(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test audio_in raising CancelledError internally cancels the call without hanging."""

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        empty: tuple[embedded_assistant_pb2.AssistResponse, ...] = ()
        for resp in empty:
            yield resp

    async def self_cancelling_mic() -> AsyncIterator[bytes]:
        yield b"\x77" * 3200
        await asyncio.sleep(0.01)
        raise asyncio.CancelledError("internal cancel")

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                with pytest.raises(asyncio.CancelledError):
                    async for _ in assistant.assist_stream(
                        audio_in=self_cancelling_mic()
                    ):
                        pass
        finally:
            await server.stop(None)

    run(asyncio.wait_for(scenario(), timeout=5.0))


def test_trailing_silence_non_16khz_aligns_to_pcm16_samples(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test non-16kHz trailing silence aligns odd max_bytes down to even PCM16 frames."""
    frame_sizes: list[int] = []

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for req in requests:
            if req.WhichOneof("type") == "audio_in":
                frame_sizes.append(len(req.audio_in))
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                _ = [
                    ev
                    async for ev in assistant.assist_stream(
                        audio_in=_chunks_from([]),
                        audio_in_sample_rate=22050,
                        trailing_silence_max_sec=0.25,
                        audio_in_chunk_size=3200,
                    )
                ]
        finally:
            await server.stop(None)

    run(asyncio.wait_for(scenario(), timeout=2.0))
    # 22050 * 2 * 0.25 = 11025 -> aligned down to 11024 even bytes, no stray 1-byte frame.
    assert sum(frame_sizes) == 11024
    assert all(size % 2 == 0 and size <= 3200 for size in frame_sizes)


def test_exact_multiple_rechunking_and_transcript_edge_cases(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test exact chunk multiples, empty transcripts skipped, and mixed stability."""
    received_sizes: list[int] = []

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for req in requests:
            if req.WhichOneof("type") == "audio_in":
                received_sizes.append(len(req.audio_in))
        # Empty transcript should be skipped.
        yield embedded_assistant_pb2.AssistResponse(
            speech_results=[
                embedded_assistant_pb2.SpeechRecognitionResult(
                    transcript="", stability=1.0
                )
            ]
        )
        # Mixed (1.0, 0.5) stability must be interim (is_final=False).
        yield embedded_assistant_pb2.AssistResponse(
            speech_results=[
                embedded_assistant_pb2.SpeechRecognitionResult(
                    transcript="hello", stability=1.0
                ),
                embedded_assistant_pb2.SpeechRecognitionResult(
                    transcript=" world", stability=0.5
                ),
            ]
        )
        yield embedded_assistant_pb2.AssistResponse(
            speech_results=[
                embedded_assistant_pb2.SpeechRecognitionResult(
                    transcript="hello world", stability=1.0
                )
            ]
        )

    async def scenario() -> list[AssistEvent]:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(credentials, api_endpoint=address) as assistant:
                return [
                    ev
                    async for ev in assistant.assist_stream(
                        audio_in=_chunks_from([b"\x01" * 1600, b"\x02" * 1600]),
                        audio_in_chunk_size=3200,
                        trailing_silence_max_sec=0.0,
                    )
                ]
        finally:
            await server.stop(None)

    events = run(scenario())
    assert received_sizes == [3200]
    assert events == [
        TranscriptEvent(text="hello world", is_final=False),
        TranscriptEvent(text="hello world", is_final=True),
    ]


def test_reuse_across_separate_event_loops_after_close(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test AssistantAsync can be reused across separate event loops after close()."""
    assistant = AssistantAsync(credentials, api_endpoint="unused")

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        req = await anext(requests)
        async for _ in requests:
            pass
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text=req.config.text_query,
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def run_once(query: str) -> list[str]:
        server, address = await serve_streaming_async(handler)
        assistant._api_endpoint = address
        try:
            async with assistant:

                async def call(q: str) -> str:
                    events = [ev async for ev in assistant.assist_stream(text_query=q)]
                    dso = next(ev for ev in events if isinstance(ev, DialogStateEvent))
                    return dso.text

                # Concurrent calls contend on _get_lock() in each event loop.
                return list(
                    await asyncio.gather(call(f"{query}-1"), call(f"{query}-2"))
                )
        finally:
            await server.stop(None)

    assert run(run_once("loop1")) == ["loop1-1", "loop1-2"]
    assert run(run_once("loop2")) == ["loop2-1", "loop2-2"]


def test_init_validates_credentials_or_access_token_provider(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test AssistantAsync requires exactly one of credentials or access_token_provider."""

    async def provider() -> str:
        return "tok"

    with pytest.raises(ValueError, match="Exactly one of credentials"):
        AssistantAsync()

    with pytest.raises(ValueError, match="Exactly one of credentials"):
        AssistantAsync(credentials, access_token_provider=provider)


def test_access_token_provider_rotates_tokens_on_shared_channel() -> None:
    """Test access_token_provider attaches per-RPC Bearer tokens on one shared channel."""
    seen_auth: list[str] = []

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        md = {str(k): str(v) for k, v in (context.invocation_metadata() or ())}
        auth = md.get("authorization", "")
        seen_auth.append(auth)
        async for _ in requests:
            pass
        await asyncio.sleep(0.02)
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text=auth,
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    tokens = iter(["tok-1", "tok-2", "tok-3", "tok-4"])

    async def provider() -> str:
        return next(tokens)

    async def scenario() -> tuple[str, str, set[str], bool]:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(
                access_token_provider=provider, api_endpoint=address
            ) as assistant:

                async def one(query: str) -> str:
                    events = [
                        ev async for ev in assistant.assist_stream(text_query=query)
                    ]
                    dso = next(ev for ev in events if isinstance(ev, DialogStateEvent))
                    return dso.text

                r1 = await one("q1")
                ch1 = assistant._channel
                r2 = await one("q2")
                ch2 = assistant._channel
                r3, r4 = await asyncio.gather(one("q3"), one("q4"))
                ch3 = assistant._channel
                same_channel = ch1 is not None and ch1 is ch2 and ch2 is ch3
                return r1, r2, {r3, r4}, same_channel
        finally:
            await server.stop(None)

    r1, r2, concurrent_res, same_channel = run(scenario())
    assert r1 == "Bearer tok-1"
    assert r2 == "Bearer tok-2"
    assert concurrent_res == {"Bearer tok-3", "Bearer tok-4"}
    assert same_channel is True
    assert set(seen_auth) == {
        "Bearer tok-1",
        "Bearer tok-2",
        "Bearer tok-3",
        "Bearer tok-4",
    }


def test_access_token_provider_uses_ssl_creds_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test access_token_provider creates SSL-only channel credentials without composite auth."""
    ssl_sentinel = object()
    captured_creds: list[object] = []

    def fake_ssl_creds() -> object:
        return ssl_sentinel

    def fail_composite(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("composite_channel_credentials should not be called")

    def capture_secure_channel(
        target: str, channel_creds: object, *args: Any, **kwargs: Any
    ) -> grpc.aio.Channel:
        captured_creds.append(channel_creds)
        return grpc.aio.insecure_channel(target, *args, **kwargs)

    monkeypatch.setattr(grpc, "ssl_channel_credentials", fake_ssl_creds)
    monkeypatch.setattr(grpc, "composite_channel_credentials", fail_composite)
    monkeypatch.setattr(grpc.aio, "secure_channel", capture_secure_channel)

    async def provider() -> str:
        return "tok"

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="ok",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(
                access_token_provider=provider, api_endpoint=address
            ) as assistant:
                events = [ev async for ev in assistant.assist_stream(text_query="hi")]
                assert len(events) == 1
        finally:
            await server.stop(None)

    run(scenario())
    assert captured_creds == [ssl_sentinel]


def test_access_token_provider_error_propagates_before_rpc_starts() -> None:
    """Test an error in access_token_provider aborts before opening channel or RPC."""
    rpc_calls = 0

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        nonlocal rpc_calls
        rpc_calls += 1
        async for _ in requests:
            pass
        yield embedded_assistant_pb2.AssistResponse()

    async def failing_provider() -> str:
        raise RuntimeError("reauth required")

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        try:
            async with AssistantAsync(
                access_token_provider=failing_provider, api_endpoint=address
            ) as assistant:
                with pytest.raises(RuntimeError, match="reauth required"):
                    async for _ in assistant.assist_stream(text_query="hi"):
                        pass
                assert assistant._channel is None
        finally:
            await server.stop(None)

    run(scenario())
    assert rpc_calls == 0


@pytest.mark.parametrize(
    "bad_grace",
    [-1.0, float("nan"), float("inf"), float("-inf")],
)
def test_close_validates_grace(
    credentials: google.oauth2.credentials.Credentials,
    bad_grace: float,
) -> None:
    """Test close() rejects negative or non-finite grace without dropping the channel."""

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="ok",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        assistant = AssistantAsync(credentials, api_endpoint=address)
        try:
            with pytest.raises(ValueError, match="grace"):
                await assistant.close(grace=bad_grace)

            _ = [ev async for ev in assistant.assist_stream(text_query="hi")]
            ch = assistant._channel
            assert ch is not None

            with pytest.raises(ValueError, match="grace"):
                await assistant.close(grace=bad_grace)
            # Invalid grace must not orphan the open channel.
            assert assistant._channel is ch
        finally:
            await assistant.close()
            await server.stop(None)

    run(scenario())


def test_close_with_grace_completes_promptly_when_idle(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test close(grace=...) returns immediately when no RPCs are active."""

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="ok",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        assistant = AssistantAsync(credentials, api_endpoint=address)
        try:
            _ = [ev async for ev in assistant.assist_stream(text_query="hi")]
            await asyncio.wait_for(assistant.close(grace=5.0), timeout=1.0)
            assert assistant._channel is None
        finally:
            await assistant.close()
            await server.stop(None)

    run(scenario())


def test_close_with_grace_waits_for_active_rpc_to_finish(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test close(grace=...) lets an in-flight RPC finish cleanly within the grace period."""
    rpc_started = asyncio.Event()
    release_rpc = asyncio.Event()

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        rpc_started.set()
        await release_rpc.wait()
        yield embedded_assistant_pb2.AssistResponse(
            dialog_state_out=embedded_assistant_pb2.DialogStateOut(
                supplemental_display_text="finished cleanly",
                microphone_mode=embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE,
            )
        )

    async def scenario() -> list[AssistEvent]:
        server, address = await serve_streaming_async(handler)
        assistant = AssistantAsync(credentials, api_endpoint=address)
        try:

            async def run_rpc() -> list[AssistEvent]:
                return [ev async for ev in assistant.assist_stream(text_query="hi")]

            rpc_task = asyncio.create_task(run_rpc())
            await rpc_started.wait()

            close_task = asyncio.create_task(assistant.close(grace=2.0))
            await asyncio.sleep(0.05)
            assert not close_task.done()

            release_rpc.set()
            events = await rpc_task
            await close_task
            assert assistant._channel is None
            return events
        finally:
            await assistant.close()
            await server.stop(None)

    assert run(asyncio.wait_for(scenario(), timeout=3.0)) == [
        DialogStateEvent(
            text="finished cleanly",
            conversation_state=None,
            microphone_mode=MicrophoneMode.CLOSE_MICROPHONE,
        )
    ]


def test_close_with_grace_cancels_active_rpc_on_timeout(
    credentials: google.oauth2.credentials.Credentials,
) -> None:
    """Test close(grace=...) cancels an active RPC once the grace period expires."""
    rpc_started = asyncio.Event()

    async def handler(
        requests: AsyncIterator[embedded_assistant_pb2.AssistRequest],
        context: grpc.aio.ServicerContext[
            embedded_assistant_pb2.AssistRequest,
            embedded_assistant_pb2.AssistResponse,
        ],
    ) -> AsyncIterator[embedded_assistant_pb2.AssistResponse]:
        async for _ in requests:
            pass
        rpc_started.set()
        await asyncio.Event().wait()
        empty: tuple[embedded_assistant_pb2.AssistResponse, ...] = ()
        for resp in empty:
            yield resp

    async def scenario() -> None:
        server, address = await serve_streaming_async(handler)
        assistant = AssistantAsync(credentials, api_endpoint=address)
        try:

            async def run_rpc() -> None:
                async for _ in assistant.assist_stream(text_query="hi"):
                    pass

            rpc_task = asyncio.create_task(run_rpc())
            await rpc_started.wait()
            await assistant.close(grace=0.1)
            assert assistant._channel is None
            with pytest.raises((grpc.RpcError, asyncio.CancelledError)):
                await rpc_task
        finally:
            await assistant.close()
            await server.stop(None)

    run(asyncio.wait_for(scenario(), timeout=3.0))
