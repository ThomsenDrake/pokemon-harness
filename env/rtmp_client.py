"""Minimal RTMP/RTMPS publisher.

Reads the ingest URL and stream key from credential files or the environment
and never puts either value on a subprocess argv. ffmpeg encodes FLV to a
pipe; this module speaks RTMP in-process.
"""
from __future__ import annotations

import os
import select
import socket
import ssl
import struct
import time
from pathlib import Path
from typing import IO
from urllib.parse import urlparse

RTMP_DEFAULT_PORT = 1935
RTMPS_DEFAULT_PORT = 443
HANDSHAKE_SIZE = 1536
DEFAULT_CHUNK_SIZE = 128
CONNECT_TIMEOUT_S = 8.0


class RtmpError(RuntimeError):
    """Publish failed. Message never includes the stream key or joined URL."""


def read_rtmp_secrets(
    *,
    credentials_directory: str | None = None,
    url: str | None = None,
    key: str | None = None,
) -> tuple[str, str]:
    cred_dir = credentials_directory
    if cred_dir is None:
        cred_dir = os.environ.get("CREDENTIALS_DIRECTORY", "")
    file_url = _read_cred_file(cred_dir, "chonk.x_rtmp_url")
    file_key = _read_cred_file(cred_dir, "chonk.x_stream_key")
    raw_url = (url if url is not None else file_url or os.environ.get("X_RTMP_URL", "")).strip()
    raw_key = (key if key is not None else file_key or os.environ.get("X_STREAM_KEY", "")).strip()
    if not raw_url:
        raise RtmpError("X_RTMP_URL is not set")
    if not raw_key:
        raise RtmpError("X_STREAM_KEY is not set")
    return raw_url, raw_key


def split_publish_target(url: str, key: str) -> tuple[str, int, str, str, bool]:
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"rtmp", "rtmps"}:
        raise RtmpError("RTMP URL must start with rtmp:// or rtmps://")
    host = parsed.hostname or ""
    if not host:
        raise RtmpError("RTMP URL is missing a host")
    tls = scheme == "rtmps"
    port = parsed.port or (RTMPS_DEFAULT_PORT if tls else RTMP_DEFAULT_PORT)
    parts = [part for part in (parsed.path or "").split("/") if part]
    stream = key.strip().lstrip("/")
    if parts and parts[-1] == stream:
        app_parts = parts[:-1]
    else:
        app_parts = parts
    app = "/".join(app_parts) if app_parts else "live"
    return host, port, app, stream, tls


class RtmpPublisher:
    def __init__(self, url: str, key: str, *, timeout_s: float = CONNECT_TIMEOUT_S) -> None:
        self._url = url
        self._key = key
        self._timeout_s = timeout_s
        self._sock: socket.socket | ssl.SSLSocket | None = None
        self._chunk_size = DEFAULT_CHUNK_SIZE
        self._stream_id = 0
        self._tx_chunk = DEFAULT_CHUNK_SIZE
        self._rx: dict[int, dict[str, int]] = {}
        self._bytes_received = 0
        self._ack_window = 2_500_000
        self._last_ack = 0

    def connect(self) -> None:
        host, port, app, stream, tls = split_publish_target(self._url, self._key)
        raw = socket.create_connection((host, port), timeout=self._timeout_s)
        raw.settimeout(self._timeout_s)
        sock: socket.socket | ssl.SSLSocket = raw
        if tls:
            context = ssl.create_default_context()
            sock = context.wrap_socket(raw, server_hostname=host)
            sock.settimeout(self._timeout_s)
        self._sock = sock
        self._handshake()
        tc_url = f"{'rtmps' if tls else 'rtmp'}://{host}/{app}"
        self._send_connect(app, tc_url)
        self._wait_for_result(1)
        self._send_create_stream()
        self._stream_id = int(self._wait_for_result(2) or 1)
        self._send_publish(stream)
        self._wait_for_publish()
        # Keep a write deadline so a stalled ingest cannot freeze the compositor.
        sock.settimeout(self._timeout_s)

    def send_flv_stream(self, source: IO[bytes]) -> None:
        header = _read_exact(source, 13)
        if len(header) < 13 or header[:3] != b"FLV":
            raise RtmpError("encoder did not produce an FLV stream")
        while True:
            self._drain_control()
            tag_header = _read_exact(source, 11)
            if len(tag_header) < 11:
                return
            tag_type = tag_header[0]
            data_size = int.from_bytes(tag_header[1:4], "big")
            timestamp = int.from_bytes(tag_header[4:7], "big") | (tag_header[7] << 24)
            payload = _read_exact(source, data_size)
            if len(payload) < data_size:
                return
            prev = _read_exact(source, 4)
            if len(prev) < 4:
                return
            if tag_type in (8, 9, 18):
                self._send_message(6 if tag_type == 9 else 4, tag_type, self._stream_id, payload, timestamp)

    def _drain_control(self) -> None:
        sock = self._require_sock()
        while self._socket_readable(sock):
            msg = self._read_message(time.monotonic() + self._timeout_s)
            if msg is None:
                return
            self._handle_control(*msg)
            if self._bytes_received - self._last_ack >= self._ack_window:
                self._send_message(2, 3, 0, self._bytes_received.to_bytes(4, "big"), 0)
                self._last_ack = self._bytes_received

    def _handle_control(self, msg_type: int, payload: bytes) -> None:
        if msg_type == 5 and len(payload) >= 4:
            window = int.from_bytes(payload[:4], "big")
            if window > 0:
                self._ack_window = window
            return
        if msg_type == 4 and len(payload) >= 6:
            event = int.from_bytes(payload[:2], "big")
            if event == 6:
                # Ping Request -> Ping Response, echo the server timestamp.
                self._send_message(2, 4, 0, b"\x00\x07" + payload[2:6], 0)

    def _socket_readable(self, sock: socket.socket | ssl.SSLSocket) -> bool:
        pending = getattr(sock, "pending", None)
        if callable(pending):
            pending_n = pending()
            if isinstance(pending_n, int) and pending_n > 0:
                return True
        try:
            ready, _, _ = select.select([sock], [], [], 0)
        except (OSError, ValueError):
            return False
        return bool(ready)

    def close(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is None:
            return
        try:
            sock.close()
        except OSError:
            pass

    def _handshake(self) -> None:
        sock = self._require_sock()
        c1 = struct.pack(">I", int(time.time()) & 0xFFFFFFFF) + b"\x00" * 4 + os.urandom(HANDSHAKE_SIZE - 8)
        sock.sendall(b"\x03" + c1)
        s0s1s2 = _recv_exact(sock, 1 + HANDSHAKE_SIZE + HANDSHAKE_SIZE)
        if not s0s1s2 or s0s1s2[0] != 3:
            raise RtmpError("RTMP handshake failed")
        s1 = s0s1s2[1 : 1 + HANDSHAKE_SIZE]
        sock.sendall(s1)

    def _send_connect(self, app: str, tc_url: str) -> None:
        payload = b"".join(
            [
                _amf0_string("connect"),
                _amf0_number(1),
                _amf0_object(
                    {
                        "app": app,
                        "type": "nonprivate",
                        "flashVer": "FMLE/3.0",
                        "tcUrl": tc_url,
                    }
                ),
            ]
        )
        self._send_message(3, 20, 0, payload, 0)

    def _send_create_stream(self) -> None:
        payload = b"".join([_amf0_string("createStream"), _amf0_number(2), _amf0_null()])
        self._send_message(3, 20, 0, payload, 0)

    def _send_publish(self, stream: str) -> None:
        payload = b"".join(
            [
                _amf0_string("publish"),
                _amf0_number(3),
                _amf0_null(),
                _amf0_string(stream),
                _amf0_string("live"),
            ]
        )
        self._send_message(3, 20, self._stream_id, payload, 0)

    def _wait_for_result(self, transaction_id: int) -> float | None:
        deadline = time.monotonic() + self._timeout_s
        while time.monotonic() < deadline:
            msg = self._read_message(deadline)
            if msg is None:
                continue
            msg_type, payload = msg
            if msg_type != 20:
                continue
            values = _amf0_decode_all(payload)
            if len(values) >= 2 and values[0] == "_result" and values[1] == float(transaction_id):
                if len(values) >= 4 and isinstance(values[3], (int, float)):
                    return float(values[3])
                return None
            if values and values[0] == "_error":
                raise RtmpError("RTMP ingest rejected the publish")
        raise RtmpError("RTMP ingest timed out")

    def _wait_for_publish(self) -> None:
        deadline = time.monotonic() + self._timeout_s
        while time.monotonic() < deadline:
            msg = self._read_message(deadline)
            if msg is None:
                continue
            msg_type, payload = msg
            if msg_type != 20:
                continue
            values = _amf0_decode_all(payload)
            if values and values[0] == "onStatus":
                info = values[3] if len(values) > 3 and isinstance(values[3], dict) else {}
                code = str(info.get("code", ""))
                if "Publish.Start" in code or code.endswith("Start"):
                    return
                if "error" in code.lower() or "fail" in code.lower() or "BadName" in code:
                    raise RtmpError("RTMP ingest rejected the publish")
            if values and values[0] == "_error":
                raise RtmpError("RTMP ingest rejected the publish")
        # Some ingest servers start accepting media without onStatus.
        return

    def _send_message(
        self,
        csid: int,
        msg_type: int,
        stream_id: int,
        payload: bytes,
        timestamp: int,
    ) -> None:
        sock = self._require_sock()
        sock.settimeout(self._timeout_s)
        ts = timestamp if timestamp < 0xFFFFFF else 0xFFFFFF
        header = bytes([(0 << 6) | (csid & 0x3F)])
        header += ts.to_bytes(3, "big")
        header += len(payload).to_bytes(3, "big")
        header += bytes([msg_type])
        header += struct.pack("<I", stream_id)
        if timestamp >= 0xFFFFFF:
            header += struct.pack(">I", timestamp)
        offset = 0
        first = True
        while offset < len(payload) or (first and not payload):
            if first:
                sock.sendall(header)
                first = False
            else:
                cont = bytes([(3 << 6) | (csid & 0x3F)])
                if timestamp >= 0xFFFFFF:
                    cont += struct.pack(">I", timestamp)
                sock.sendall(cont)
            chunk = payload[offset : offset + self._tx_chunk]
            if chunk:
                sock.sendall(chunk)
            offset += len(chunk)
            if not payload:
                break

    def _read_message(self, deadline: float) -> tuple[int, bytes] | None:
        sock = self._require_sock()
        remaining = max(0.05, deadline - time.monotonic())
        sock.settimeout(remaining)
        try:
            basic = _recv_exact(sock, 1)
        except (TimeoutError, socket.timeout):
            return None
        if not basic:
            raise RtmpError("RTMP ingest closed the connection")
        fmt = basic[0] >> 6
        csid = basic[0] & 0x3F
        if csid == 0:
            csid = 64 + _recv_exact(sock, 1)[0]
        elif csid == 1:
            extra = _recv_exact(sock, 2)
            csid = 64 + extra[0] + (extra[1] << 8)
        state = self._rx.setdefault(
            csid, {"timestamp": 0, "msg_len": 0, "msg_type": 0, "stream_id": 0}
        )
        if fmt == 0:
            hdr = _recv_exact(sock, 11)
            state["timestamp"] = int.from_bytes(hdr[0:3], "big")
            state["msg_len"] = int.from_bytes(hdr[3:6], "big")
            state["msg_type"] = hdr[6]
            state["stream_id"] = struct.unpack("<I", hdr[7:11])[0]
        elif fmt == 1:
            hdr = _recv_exact(sock, 7)
            state["timestamp"] = int.from_bytes(hdr[0:3], "big")
            state["msg_len"] = int.from_bytes(hdr[3:6], "big")
            state["msg_type"] = hdr[6]
        elif fmt == 2:
            hdr = _recv_exact(sock, 3)
            state["timestamp"] = int.from_bytes(hdr[0:3], "big")
        timestamp = state["timestamp"]
        msg_len = state["msg_len"]
        msg_type = state["msg_type"]
        if timestamp == 0xFFFFFF:
            timestamp = int.from_bytes(_recv_exact(sock, 4), "big")
            state["timestamp"] = timestamp
        payload = bytearray()
        left = msg_len
        first = True
        while left > 0:
            if not first:
                bh = _recv_exact(sock, 1)
                if (bh[0] >> 6) != 3:
                    raise RtmpError("RTMP chunk stream desynchronized")
                if timestamp >= 0xFFFFFF:
                    _recv_exact(sock, 4)
            take = min(self._chunk_size, left)
            payload.extend(_recv_exact(sock, take))
            left -= take
            first = False
        if msg_type == 1 and len(payload) >= 4:
            self._chunk_size = int.from_bytes(payload[:4], "big") or DEFAULT_CHUNK_SIZE
        elif msg_type == 5 and len(payload) >= 4:
            window = int.from_bytes(payload[:4], "big")
            if window > 0:
                self._ack_window = window
        self._bytes_received += 1 + len(payload)
        return msg_type, bytes(payload)

    def _require_sock(self) -> socket.socket | ssl.SSLSocket:
        if self._sock is None:
            raise RtmpError("RTMP socket is not connected")
        return self._sock


def publish_flv(source: IO[bytes], url: str, key: str, *, timeout_s: float = CONNECT_TIMEOUT_S) -> None:
    publisher = RtmpPublisher(url, key, timeout_s=timeout_s)
    try:
        publisher.connect()
        publisher.send_flv_stream(source)
    except RtmpError:
        raise
    except (OSError, TimeoutError, ssl.SSLError) as exc:
        raise RtmpError("RTMP publish failed") from exc
    finally:
        publisher.close()


def _read_cred_file(directory: str, name: str) -> str:
    if not directory:
        return ""
    path = Path(directory) / name
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _recv_exact(sock: socket.socket | ssl.SSLSocket, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    if len(buf) < size:
        raise RtmpError("RTMP ingest closed the connection")
    return bytes(buf)


def _read_exact(source: IO[bytes], size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = source.read(size - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _amf0_number(value: float) -> bytes:
    return b"\x00" + struct.pack(">d", float(value))


def _amf0_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return b"\x02" + struct.pack(">H", len(encoded)) + encoded


def _amf0_null() -> bytes:
    return b"\x05"


def _amf0_object(values: dict[str, str]) -> bytes:
    out = bytearray(b"\x03")
    for key, value in values.items():
        encoded = key.encode("utf-8")
        out.extend(struct.pack(">H", len(encoded)))
        out.extend(encoded)
        out.extend(_amf0_string(value))
    out.extend(b"\x00\x00\x09")
    return bytes(out)


def _amf0_decode_all(payload: bytes) -> list[object]:
    values: list[object] = []
    offset = 0
    while offset < len(payload):
        value, offset = _amf0_decode(payload, offset)
        values.append(value)
    return values


def _amf0_decode(payload: bytes, offset: int) -> tuple[object, int]:
    if offset >= len(payload):
        return None, offset
    marker = payload[offset]
    offset += 1
    if marker == 0x00:
        return struct.unpack(">d", payload[offset : offset + 8])[0], offset + 8
    if marker == 0x01:
        return bool(payload[offset]), offset + 1
    if marker == 0x02:
        length = struct.unpack(">H", payload[offset : offset + 2])[0]
        offset += 2
        return payload[offset : offset + length].decode("utf-8", "replace"), offset + length
    if marker == 0x03:
        obj: dict[str, object] = {}
        while offset + 3 <= len(payload):
            if payload[offset : offset + 3] == b"\x00\x00\x09":
                return obj, offset + 3
            length = struct.unpack(">H", payload[offset : offset + 2])[0]
            offset += 2
            key = payload[offset : offset + length].decode("utf-8", "replace")
            offset += length
            value, offset = _amf0_decode(payload, offset)
            obj[key] = value
        return obj, offset
    if marker == 0x05:
        return None, offset
    if marker == 0x08:
        count = struct.unpack(">I", payload[offset : offset + 4])[0]
        offset += 4
        obj = {}
        for _ in range(count):
            length = struct.unpack(">H", payload[offset : offset + 2])[0]
            offset += 2
            key = payload[offset : offset + length].decode("utf-8", "replace")
            offset += length
            value, offset = _amf0_decode(payload, offset)
            obj[key] = value
        if payload[offset : offset + 3] == b"\x00\x00\x09":
            offset += 3
        return obj, offset
    return None, len(payload)
