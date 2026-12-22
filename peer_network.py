"""Foliowick peer network MVP (stdlib only).

Opt-in peer-to-peer messaging between Foliowick / Local Research Bridge
instances.  Design rules, in order of importance:

* **Off by default.**  Constructing a :class:`PeerNetwork` opens no sockets.
  The TCP listener (port 8795, ``0.0.0.0``) and UDP LAN discovery only run
  after ``set_enabled(True)``.
* **Nothing is shared automatically.**  Incoming connections and share
  requests land in a pending-approvals queue.  Per-peer sharing rules
  (``messages``, ``paper_metadata``, ``notes``, ``goal_status``) default to
  deny-all, and this MVP's wire protocol carries *only* short text messages
  and share *requests* -- it has no file, library, paper, note, goal or chat
  access at all, so there is nothing for a peer to read even if a rule flag
  is switched on.  The non-message rule flags exist so the approval UI and
  stored state are ready before any such feature is built.
* **Identity** is a static X25519 keypair in ``data/peers/identity.json``
  (mode 0600 where the OS supports it).  The private key is never returned
  by any API function; only the public key and its fingerprint
  (``peer_id = SHA-256(public_key)`` hex) are exposed.
* **Invites** are single-use, expire after 24 hours, and are base64url JSON
  with exactly ``v, peer_id, pubkey, host, port, secret, expiry, name``.
  The inviter stores the secret in ``data/peers/invites.json`` (0600) until
  first use, then wipes it; only its hash is kept afterwards so reuse can
  be recognised and rejected.  Treat an invite code like a password until
  it is used or expires.
* **Handshake**: ephemeral X25519 + static X25519 DH (+ the invite secret
  on first join) are combined with HKDF-SHA256 into separate
  initiator->responder and responder->initiator keys.  Frames are
  length-prefixed JSON encrypted with ChaCha20-Poly1305; the AEAD nonce is
  derived from a strictly increasing per-direction counter that is also
  sent in the frame header, so replayed, reordered or tampered frames are
  rejected before any payload is acted on.  Each message uses a fresh TCP
  connection and fresh ephemeral keys, so no session keys are stored.
* **Crypto is pure Python** (RFC 7748 X25519, RFC 8439 ChaCha20-Poly1305)
  because the MVP must have zero external dependencies.  Pure-Python
  big-int arithmetic is *not* constant-time, so this is not side-channel
  resistant; it is suitable for an opt-in LAN MVP, not for hostile
  multi-tenant environments.  Swap in a vetted library before shipping
  beyond that.

State files (under ``data/peers/`` by default)::

    identity.json   static keypair (private -- never share)
    peers.json      known peers, sharing rules, pending approvals
    invites.json    outstanding/used invite secrets (private)
    messages.jsonl  delivered incoming/outgoing messages, one JSON per line

Typical flow::

    a = PeerNetwork(name="Alice"); a.set_enabled(True)
    code = a.create_invite("Alice", host="192.168.1.10")   # hand to Bob
    b = PeerNetwork(name="Bob");   b.set_enabled(True)
    b.join(code)                       # -> pending approval on Alice
    pending = a.list_pending()[0]
    a.approve(pending["id"], True)
    a.set_rules(b.peer_id, {"messages": True})   # Alice accepts messages
    b.set_rules(a.peer_id, {"messages": True})   # Bob may send them
    b.send_message(a.peer_id, "hello")
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import socket
import struct
import threading
import time
import uuid
from pathlib import Path

__all__ = [
    "PeerNetwork",
    "PeerNetworkError",
    "DisabledError",
    "InviteError",
    "UnknownPeerError",
    "SharingDeniedError",
    "AuthenticationError",
    "x25519",
    "x25519_public_key",
    "generate_keypair",
    "chacha20_poly1305_encrypt",
    "chacha20_poly1305_decrypt",
    "poly1305_mac",
    "hkdf_sha256",
    "fingerprint",
    "SecureChannel",
    "DEFAULT_PORT",
    "DEFAULT_DISCOVERY_PORT",
    "SHARING_RULES",
    "status",
    "set_enabled",
    "create_invite",
    "join",
    "approve",
    "set_rules",
    "send_message",
    "disconnect",
    "remove_peer",
    "list_discovered",
    "list_peers",
    "list_pending",
]

DEFAULT_PORT = 8795
DEFAULT_DISCOVERY_PORT = 8796
PROTOCOL_VERSION = 1
INVITE_TTL_SECONDS = 24 * 60 * 60
SHARING_RULES = ("messages", "paper_metadata", "notes", "goal_status")

_MAX_PLAIN_FRAME = 16 * 1024
_MAX_FRAME = 256 * 1024
_MAX_TEXT_CHARS = 16 * 1024
_FRAME_HEADER = struct.Struct(">I")


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------

class PeerNetworkError(Exception):
    """Base class for peer-network failures."""


class DisabledError(PeerNetworkError):
    """Raised when an operation needs the peer network to be enabled."""


class InviteError(PeerNetworkError):
    """Raised for malformed, expired, reused or unknown invite codes."""


class UnknownPeerError(PeerNetworkError, KeyError):
    """Raised when a peer_id is not in the known-peers store."""


class SharingDeniedError(PeerNetworkError, PermissionError):
    """Raised when approval / sharing rules do not permit an operation."""


class AuthenticationError(PeerNetworkError):
    """Raised when a frame fails AEAD verification or replay checks."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(text) -> bytes:
    if not isinstance(text, str):
        raise ValueError("expected base64url string")
    padded = text + "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def fingerprint(public_key: bytes) -> str:
    """peer_id for a public key: hex SHA-256 of the raw key bytes."""
    return hashlib.sha256(public_key).hexdigest()


def default_rules() -> dict:
    return {rule: False for rule in SHARING_RULES}


def _clean_name(name, fallback="Foliowick") -> str:
    if not isinstance(name, str):
        name = fallback
    name = "".join(ch for ch in name.strip() if ch.isprintable())[:64]
    return name or fallback


def _clean_host(host) -> str:
    if not isinstance(host, str) or not host.strip() or len(host) > 255:
        raise ValueError("host must be a non-empty string")
    host = host.strip()
    if any(ch.isspace() or not ch.isprintable() for ch in host):
        raise ValueError("host contains invalid characters")
    return host


def _atomic_write_json(path: Path, payload: dict, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    if private:
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    os.replace(tmp, path)
    if private:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _read_json(path: Path, fallback):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return fallback
    except (OSError, ValueError) as exc:
        raise PeerNetworkError(f"corrupt state file {path}: {exc}") from exc


# --------------------------------------------------------------------------
# X25519 (RFC 7748), pure Python
# --------------------------------------------------------------------------

_P = 2 ** 255 - 19
_A24 = 121665  # (486662 - 2) / 4
_BASE_POINT = (9).to_bytes(32, "little")


def _clamp(scalar: bytes) -> int:
    k = bytearray(scalar)
    k[0] &= 248
    k[31] &= 127
    k[31] |= 64
    return int.from_bytes(k, "little")


def x25519(scalar: bytes, u_coordinate: bytes) -> bytes:
    """RFC 7748 X25519 function: 32-byte scalar, 32-byte u-coordinate."""
    if len(scalar) != 32 or len(u_coordinate) != 32:
        raise ValueError("X25519 inputs must be 32 bytes each")
    k = _clamp(scalar)
    u_bytes = bytearray(u_coordinate)
    u_bytes[31] &= 127  # mask the top bit, per RFC 7748 section 5
    x1 = int.from_bytes(u_bytes, "little") % _P

    # Montgomery ladder.
    x2, z2 = 1, 0
    x3, z3 = x1, 1
    swap = 0
    for t in range(254, -1, -1):
        bit = (k >> t) & 1
        swap ^= bit
        if swap:
            x2, x3 = x3, x2
            z2, z3 = z3, z2
        swap = bit

        a = (x2 + z2) % _P
        aa = (a * a) % _P
        b = (x2 - z2) % _P
        bb = (b * b) % _P
        e = (aa - bb) % _P
        c = (x3 + z3) % _P
        d = (x3 - z3) % _P
        da = (d * a) % _P
        cb = (c * b) % _P
        x3 = ((da + cb) ** 2) % _P
        z3 = (x1 * ((da - cb) ** 2)) % _P
        x2 = (aa * bb) % _P
        z2 = (e * (aa + _A24 * e)) % _P
    if swap:
        x2, x3 = x3, x2
        z2, z3 = z3, z2

    result = (x2 * pow(z2, _P - 2, _P)) % _P
    return result.to_bytes(32, "little")


def x25519_public_key(private_key: bytes) -> bytes:
    return x25519(private_key, _BASE_POINT)


def generate_keypair() -> tuple:
    """Return (private_key, public_key), each 32 bytes."""
    private_key = secrets.token_bytes(32)
    return private_key, x25519_public_key(private_key)


def _dh(private_key: bytes, peer_public_key: bytes) -> bytes:
    shared = x25519(private_key, peer_public_key)
    if shared == b"\x00" * 32:
        # Small-order peer public key: contributory behaviour failure.
        raise AuthenticationError("peer public key produced an all-zero DH secret")
    return shared


# --------------------------------------------------------------------------
# ChaCha20-Poly1305 (RFC 8439), pure Python
# --------------------------------------------------------------------------

_MASK32 = 0xFFFFFFFF


def _rotl32(value: int, count: int) -> int:
    return ((value << count) | (value >> (32 - count))) & _MASK32


def _quarter_round(state, a, b, c, d):
    state[a] = (state[a] + state[b]) & _MASK32
    state[d] = _rotl32(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & _MASK32
    state[b] = _rotl32(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b]) & _MASK32
    state[d] = _rotl32(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & _MASK32
    state[b] = _rotl32(state[b] ^ state[c], 7)


def _chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    constants = b"expand 32-byte k"
    state = list(struct.unpack("<4I", constants))
    state += list(struct.unpack("<8I", key))
    state.append(counter & _MASK32)
    state += list(struct.unpack("<3I", nonce))
    working = list(state)
    for _ in range(10):
        _quarter_round(working, 0, 4, 8, 12)
        _quarter_round(working, 1, 5, 9, 13)
        _quarter_round(working, 2, 6, 10, 14)
        _quarter_round(working, 3, 7, 11, 15)
        _quarter_round(working, 0, 5, 10, 15)
        _quarter_round(working, 1, 6, 11, 12)
        _quarter_round(working, 2, 7, 8, 13)
        _quarter_round(working, 3, 4, 9, 14)
    return struct.pack("<16I", *[((w + s) & _MASK32) for w, s in zip(working, state)])


def _chacha20_xor(key: bytes, nonce: bytes, counter: int, data: bytes) -> bytes:
    out = bytearray()
    for offset in range(0, len(data), 64):
        block = _chacha20_block(key, counter, nonce)
        counter += 1
        chunk = data[offset:offset + 64]
        out.extend(x ^ y for x, y in zip(chunk, block))
    return bytes(out)


def poly1305_mac(message: bytes, key: bytes) -> bytes:
    """RFC 8439 section 2.5 Poly1305 one-time authenticator (16-byte tag)."""
    if len(key) != 32:
        raise ValueError("Poly1305 key must be 32 bytes")
    r = int.from_bytes(key[:16], "little") & 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF
    s = int.from_bytes(key[16:], "little")
    prime = (1 << 130) - 5
    accumulator = 0
    for offset in range(0, len(message), 16):
        chunk = message[offset:offset + 16]
        n = int.from_bytes(chunk, "little") + (1 << (8 * len(chunk)))
        accumulator = ((accumulator + n) * r) % prime
    tag = (accumulator + s) % (1 << 128)
    return tag.to_bytes(16, "little")


def _pad16(data: bytes) -> bytes:
    return b"" if len(data) % 16 == 0 else b"\x00" * (16 - len(data) % 16)


def chacha20_poly1305_encrypt(key: bytes, nonce: bytes, plaintext: bytes,
                              aad: bytes = b"") -> bytes:
    """Return ciphertext || 16-byte Poly1305 tag (RFC 8439 section 2.8)."""
    if len(key) != 32 or len(nonce) != 12:
        raise ValueError("ChaCha20-Poly1305 needs a 32-byte key and 12-byte nonce")
    poly_key = _chacha20_block(key, 0, nonce)[:32]
    ciphertext = _chacha20_xor(key, nonce, 1, plaintext)
    mac_data = (
        aad + _pad16(aad)
        + ciphertext + _pad16(ciphertext)
        + struct.pack("<Q", len(aad))
        + struct.pack("<Q", len(ciphertext))
    )
    return ciphertext + poly1305_mac(mac_data, poly_key)


def chacha20_poly1305_decrypt(key: bytes, nonce: bytes, ciphertext_and_tag: bytes,
                              aad: bytes = b"") -> bytes:
    """Verify and decrypt; raise AuthenticationError on any tampering."""
    if len(key) != 32 or len(nonce) != 12:
        raise ValueError("ChaCha20-Poly1305 needs a 32-byte key and 12-byte nonce")
    if len(ciphertext_and_tag) < 16:
        raise AuthenticationError("ciphertext too short")
    ciphertext, tag = ciphertext_and_tag[:-16], ciphertext_and_tag[-16:]
    poly_key = _chacha20_block(key, 0, nonce)[:32]
    mac_data = (
        aad + _pad16(aad)
        + ciphertext + _pad16(ciphertext)
        + struct.pack("<Q", len(aad))
        + struct.pack("<Q", len(ciphertext))
    )
    expected = poly1305_mac(mac_data, poly_key)
    if not hmac.compare_digest(expected, tag):
        raise AuthenticationError("ChaCha20-Poly1305 tag verification failed")
    return _chacha20_xor(key, nonce, 1, ciphertext)


# --------------------------------------------------------------------------
# HKDF-SHA256 (RFC 5869)
# --------------------------------------------------------------------------

def hkdf_sha256(ikm: bytes, salt: bytes = b"", info: bytes = b"",
                length: int = 32) -> bytes:
    if length < 1 or length > 255 * 32:
        raise ValueError("invalid HKDF output length")
    if not salt:
        salt = b"\x00" * 32
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    okm = b""
    block = b""
    counter = 1
    while len(okm) < length:
        block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha256).digest()
        okm += block
        counter += 1
    return okm[:length]


# --------------------------------------------------------------------------
# Length-prefixed framing + AEAD secure channel
# --------------------------------------------------------------------------

def _send_raw_frame(sock: socket.socket, payload: bytes) -> None:
    if len(payload) > _MAX_FRAME:
        raise PeerNetworkError("frame too large")
    sock.sendall(_FRAME_HEADER.pack(len(payload)) + payload)


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks = []
    remaining = count
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("connection closed by peer")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_raw_frame(sock: socket.socket, max_size: int = _MAX_FRAME) -> bytes:
    header = _recv_exact(sock, _FRAME_HEADER.size)
    (length,) = _FRAME_HEADER.unpack(header)
    if length > max_size:
        raise AuthenticationError("frame exceeds size limit")
    return _recv_exact(sock, length)


def _send_plain_json(sock: socket.socket, payload: dict) -> None:
    _send_raw_frame(sock, json.dumps(payload, separators=(",", ":")).encode("utf-8"))


def _recv_plain_json(sock: socket.socket) -> dict:
    raw = _recv_raw_frame(sock, _MAX_PLAIN_FRAME)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise AuthenticationError("malformed handshake frame") from exc
    if not isinstance(payload, dict):
        raise AuthenticationError("handshake frame is not a JSON object")
    return payload


class SecureChannel:
    """AEAD JSON frames over a connected socket.

    Wire payload (inside the length prefix) is
    ``counter (8 bytes, big-endian) || ciphertext || tag``.  The AEAD nonce
    is ``0x00000000 || counter``; receivers require the counter to be
    exactly the next expected value, so replayed or reordered frames are
    rejected, and any bit-flip fails Poly1305 verification.
    """

    def __init__(self, send_key: bytes, recv_key: bytes,
                 send_aad: bytes, recv_aad: bytes):
        self._send_key = send_key
        self._recv_key = recv_key
        self._send_aad = send_aad
        self._recv_aad = recv_aad
        self._send_counter = 0
        self._recv_counter = 0

    @staticmethod
    def _nonce(counter: int) -> bytes:
        return b"\x00\x00\x00\x00" + counter.to_bytes(8, "big")

    def encrypt_frame(self, payload: dict) -> bytes:
        counter = self._send_counter
        self._send_counter += 1
        plaintext = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        sealed = chacha20_poly1305_encrypt(
            self._send_key, self._nonce(counter), plaintext, self._send_aad)
        return counter.to_bytes(8, "big") + sealed

    def decrypt_frame(self, frame: bytes) -> dict:
        if len(frame) < 8 + 16:
            raise AuthenticationError("secure frame too short")
        counter = int.from_bytes(frame[:8], "big")
        if counter != self._recv_counter:
            raise AuthenticationError(
                f"replay/out-of-order frame: counter {counter}, "
                f"expected {self._recv_counter}")
        plaintext = chacha20_poly1305_decrypt(
            self._recv_key, self._nonce(counter), frame[8:], self._recv_aad)
        self._recv_counter += 1
        try:
            payload = json.loads(plaintext.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise AuthenticationError("decrypted frame is not valid JSON") from exc
        if not isinstance(payload, dict):
            raise AuthenticationError("decrypted frame is not a JSON object")
        return payload

    def send(self, sock: socket.socket, payload: dict) -> None:
        _send_raw_frame(sock, self.encrypt_frame(payload))

    def recv(self, sock: socket.socket) -> dict:
        return self.decrypt_frame(_recv_raw_frame(sock))


def _derive_channel_keys(mode: str, initiator_id: str, responder_id: str,
                         initiator_eph_pub: bytes, responder_eph_pub: bytes,
                         ephemeral_dh: bytes, static_dh: bytes,
                         invite_secret: bytes = b""):
    """HKDF over ephemeral DH || static DH (|| invite secret on join)."""
    transcript = json.dumps(
        {"v": PROTOCOL_VERSION, "mode": mode,
         "initiator": initiator_id, "responder": responder_id,
         "initiator_ephemeral": _b64encode(initiator_eph_pub),
         "responder_ephemeral": _b64encode(responder_eph_pub)},
        separators=(",", ":"), sort_keys=True).encode("utf-8")
    salt = hashlib.sha256(transcript).digest()
    ikm = ephemeral_dh + static_dh + invite_secret
    material = hkdf_sha256(ikm, salt=salt,
                           info=b"foliowick-peer-v1:" + mode.encode("ascii"),
                           length=64)
    return material[:32], material[32:]  # initiator->responder, responder->initiator


# --------------------------------------------------------------------------
# Peer network node
# --------------------------------------------------------------------------

class PeerNetwork:
    """One Foliowick peer-network node.  Disabled (no sockets) by default.

    ``data_dir`` defaults to ``data/peers`` relative to the working
    directory.  ``port``/``bind_host``/``discovery_port`` exist mainly so
    tests (and multi-instance machines) can run several nodes on one host;
    the defaults are the specified 8795 / ``0.0.0.0`` / 8796.
    """

    def __init__(self, data_dir=None, name="Foliowick", port=DEFAULT_PORT,
                 bind_host="0.0.0.0", discovery_port=DEFAULT_DISCOVERY_PORT,
                 enable_discovery=True, discovery_interval=5.0, time_fn=None):
        self.data_dir = Path(data_dir) if data_dir is not None else Path("data/peers")
        self.name = _clean_name(name)
        self.port = int(port)
        self.bind_host = bind_host
        self.discovery_port = int(discovery_port)
        self.enable_discovery = bool(enable_discovery)
        self.discovery_interval = float(discovery_interval)
        self._time = time_fn or time.time

        self._lock = threading.RLock()
        self._enabled = False
        self._listener = None
        self._actual_port = None
        self._accept_thread = None
        self._discovery_socket = None
        self._discovery_thread = None
        self._discovery_error = None
        self._stop = threading.Event()
        self._discovered = {}

        self.data_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.data_dir, 0o700)
        except OSError:
            pass
        self._private_key, self._public_key = self._load_or_create_identity()
        self.peer_id = fingerprint(self._public_key)
        self._peers, self._pending = self._load_peers()
        self._invites = self._load_invites()

    # -- identity / state files -------------------------------------------

    @property
    def _identity_path(self):
        return self.data_dir / "identity.json"

    @property
    def _peers_path(self):
        return self.data_dir / "peers.json"

    @property
    def _invites_path(self):
        return self.data_dir / "invites.json"

    @property
    def _messages_path(self):
        return self.data_dir / "messages.jsonl"

    def _load_or_create_identity(self):
        stored = _read_json(self._identity_path, None)
        if stored is None:
            private_key, public_key = generate_keypair()
            _atomic_write_json(self._identity_path, {
                "v": PROTOCOL_VERSION,
                "peer_id": fingerprint(public_key),
                "public_key": _b64encode(public_key),
                "private_key": _b64encode(private_key),
                "created_at": int(self._time()),
            }, private=True)
            return private_key, public_key
        try:
            private_key = _b64decode(stored["private_key"])
            public_key = _b64decode(stored["public_key"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PeerNetworkError(f"corrupt identity file {self._identity_path}") from exc
        if len(private_key) != 32 or x25519_public_key(private_key) != public_key:
            raise PeerNetworkError(
                f"identity file {self._identity_path} does not match its public key; "
                "refusing to overwrite it")
        return private_key, public_key

    def _load_peers(self):
        stored = _read_json(self._peers_path, {"peers": {}, "pending": []})
        peers = {}
        for peer_id, record in (stored.get("peers") or {}).items():
            rules = default_rules()
            for rule in SHARING_RULES:
                rules[rule] = bool((record.get("rules") or {}).get(rule, False))
            peers[peer_id] = {
                "peer_id": peer_id,
                "public_key": record.get("public_key", ""),
                "name": _clean_name(record.get("name")),
                "host": record.get("host", ""),
                "port": int(record.get("port") or DEFAULT_PORT),
                "approved": bool(record.get("approved", False)),
                "rules": rules,
                "created_at": record.get("created_at"),
                "last_seen": record.get("last_seen"),
            }
        pending = [p for p in (stored.get("pending") or []) if isinstance(p, dict)]
        return peers, pending

    def _load_invites(self):
        stored = _read_json(self._invites_path, {"invites": []})
        return [i for i in (stored.get("invites") or []) if isinstance(i, dict)]

    def _save_peers_locked(self):
        _atomic_write_json(self._peers_path, {
            "v": PROTOCOL_VERSION, "peers": self._peers, "pending": self._pending,
        }, private=True)

    def _save_invites_locked(self):
        _atomic_write_json(self._invites_path, {
            "v": PROTOCOL_VERSION, "invites": self._invites,
        }, private=True)

    def _append_message(self, record: dict) -> None:
        with self._lock:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            with open(self._messages_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")

    # -- public read-only API ----------------------------------------------

    @property
    def public_key(self) -> bytes:
        return self._public_key

    @property
    def fingerprint(self) -> str:
        return self.peer_id

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def actual_port(self):
        """Bound TCP port while enabled (differs from ``port`` if port=0)."""
        return self._actual_port

    def status(self) -> dict:
        """Snapshot for the UI.  Contains no private key or invite secret."""
        with self._lock:
            return {
                "enabled": self._enabled,
                "peer_id": self.peer_id,
                "fingerprint": self.peer_id,
                "public_key": _b64encode(self._public_key),
                "name": self.name,
                "host": self.bind_host,
                "port": self._actual_port if self._enabled else self.port,
                "discovery_port": self.discovery_port,
                "discovery_enabled": bool(self._enabled and self.enable_discovery
                                          and self._discovery_socket is not None),
                "discovery_error": self._discovery_error,
                "peers": self.list_peers(),
                "pending": self.list_pending(),
                "discovered": self.list_discovered(),
                "sharing_rules": list(SHARING_RULES),
                "default_rules": default_rules(),
            }

    def list_peers(self) -> list:
        with self._lock:
            return [dict(p, rules=dict(p["rules"]))
                    for p in sorted(self._peers.values(), key=lambda p: p["peer_id"])]

    def list_pending(self) -> list:
        with self._lock:
            return [dict(p) for p in self._pending]

    def list_discovered(self) -> list:
        with self._lock:
            return [dict(d) for d in sorted(self._discovered.values(),
                                             key=lambda d: d["peer_id"])]

    def list_messages(self, peer_id=None, limit=100) -> list:
        messages = []
        try:
            with open(self._messages_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if peer_id is None or record.get("peer_id") == peer_id:
                        messages.append(record)
        except FileNotFoundError:
            return []
        return messages[-limit:] if limit else messages

    # -- enable / disable ---------------------------------------------------

    def set_enabled(self, enabled: bool) -> dict:
        """Start or stop the TCP listener and UDP discovery.  Idempotent."""
        with self._lock:
            if bool(enabled) == self._enabled:
                return self.status()
            if enabled:
                self._start_locked()
            else:
                self._stop_locked()
            return self.status()

    def close(self) -> None:
        self.set_enabled(False)

    def _start_locked(self):
        self._stop.clear()
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((self.bind_host, self.port))
            listener.listen(16)
            listener.settimeout(0.2)
        except OSError:
            listener.close()
            raise
        self._listener = listener
        self._actual_port = listener.getsockname()[1]
        self._enabled = True
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="foliowick-peer-accept", daemon=True)
        self._accept_thread.start()
        if self.enable_discovery:
            self._start_discovery_locked()

    def _stop_locked(self):
        self._stop.set()
        self._enabled = False
        for sock in (self._listener, self._discovery_socket):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        self._listener = None
        self._discovery_socket = None
        self._actual_port = None
        deadline = time.monotonic() + 2.0
        for thread in (self._accept_thread, self._discovery_thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
        self._accept_thread = None
        self._discovery_thread = None
        with self._lock:
            self._discovered.clear()

    def _require_enabled(self):
        if not self._enabled:
            raise DisabledError("peer network is disabled (opt-in, default off)")

    # -- UDP LAN discovery ---------------------------------------------------

    def _start_discovery_locked(self):
        self._discovery_error = None
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.bind(("0.0.0.0", self.discovery_port))
            sock.settimeout(0.2)
        except OSError as exc:
            # Discovery is a convenience; the TCP listener still works via
            # invite codes.  Surface the failure in status() instead of
            # silently pretending discovery is running.
            sock.close()
            self._discovery_error = str(exc)
            return
        self._discovery_socket = sock
        self._discovery_thread = threading.Thread(
            target=self._discovery_loop, name="foliowick-peer-discovery", daemon=True)
        self._discovery_thread.start()

    def _discovery_loop(self):
        sock = self._discovery_socket
        last_announce = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if now - last_announce >= self.discovery_interval:
                last_announce = now
                # Announce peer_id/name/port only -- nothing else.
                payload = json.dumps({
                    "peer_id": self.peer_id,
                    "name": self.name,
                    "port": self._actual_port,
                }, separators=(",", ":")).encode("utf-8")
                try:
                    sock.sendto(payload, ("255.255.255.255", self.discovery_port))
                    self._discovery_error = None
                except OSError as exc:
                    # e.g. sandboxed VMs that forbid UDP sends; receiving
                    # still works, and status() surfaces the problem.
                    self._discovery_error = f"discovery broadcast failed: {exc}"
            try:
                data, addr = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            self._handle_announce(data, addr)

    def _handle_announce(self, data: bytes, addr) -> None:
        try:
            payload = json.loads(data.decode("utf-8"))
            peer_id = payload["peer_id"]
            port = int(payload["port"])
            name = _clean_name(payload.get("name"))
        except (ValueError, UnicodeDecodeError, KeyError, TypeError):
            return
        if not isinstance(peer_id, str) or len(peer_id) != 64 or peer_id == self.peer_id:
            return
        if not (1 <= port <= 65535):
            return
        with self._lock:
            self._discovered[peer_id] = {
                "peer_id": peer_id, "name": name, "host": addr[0],
                "port": port, "last_seen": int(self._time()),
            }

    # -- invites -------------------------------------------------------------

    def create_invite(self, name=None, host="127.0.0.1") -> str:
        """Create a single-use invite code expiring in 24 hours.

        ``name`` is the display name shown to the joiner (defaults to this
        node's name); ``host`` is the address the joiner should dial.
        """
        self._require_enabled()
        host = _clean_host(host)
        secret = secrets.token_bytes(32)
        expiry = int(self._time()) + INVITE_TTL_SECONDS
        payload = {
            "v": PROTOCOL_VERSION,
            "peer_id": self.peer_id,
            "pubkey": _b64encode(self._public_key),
            "host": host,
            "port": self._actual_port,
            "secret": _b64encode(secret),
            "expiry": expiry,
            "name": _clean_name(name, fallback=self.name),
        }
        with self._lock:
            self._prune_invites_locked()
            self._invites.append({
                "secret_hash": hashlib.sha256(secret).hexdigest(),
                "secret": _b64encode(secret),
                "expiry": expiry,
                "used": False,
                "created_at": int(self._time()),
                "name": payload["name"],
            })
            self._save_invites_locked()
        return _b64encode(json.dumps(payload, separators=(",", ":"),
                                     sort_keys=True).encode("utf-8"))

    def _prune_invites_locked(self):
        now = int(self._time())
        kept = []
        for invite in self._invites:
            if invite.get("used"):
                kept.append(invite)  # hash retained so reuse is recognised
            elif int(invite.get("expiry") or 0) > now:
                kept.append(invite)
            # Expired unused invites are dropped (secret wiped with them).
        self._invites = kept

    @staticmethod
    def decode_invite(code: str) -> dict:
        """Decode and structurally validate an invite code (no network)."""
        try:
            payload = json.loads(_b64decode(code.strip()).decode("utf-8"))
        except (ValueError, UnicodeDecodeError, AttributeError) as exc:
            raise InviteError("invite code is not valid base64url JSON") from exc
        if not isinstance(payload, dict):
            raise InviteError("invite code is not a JSON object")
        if payload.get("v") != PROTOCOL_VERSION:
            raise InviteError("unsupported invite version")
        try:
            public_key = _b64decode(payload["pubkey"])
            secret = _b64decode(payload["secret"])
            port = int(payload["port"])
            expiry = int(payload["expiry"])
            host = _clean_host(payload["host"])
        except (KeyError, TypeError, ValueError) as exc:
            raise InviteError("invite code is missing or has invalid fields") from exc
        if len(public_key) != 32 or len(secret) != 32 or not (1 <= port <= 65535):
            raise InviteError("invite code has invalid key, secret or port")
        if payload.get("peer_id") != fingerprint(public_key):
            raise InviteError("invite peer_id does not match its public key")
        return {
            "v": PROTOCOL_VERSION,
            "peer_id": payload["peer_id"],
            "pubkey": payload["pubkey"],
            "public_key": public_key,
            "host": host,
            "port": port,
            "secret": secret,
            "expiry": expiry,
            "name": _clean_name(payload.get("name")),
        }

    def join(self, code: str) -> dict:
        """Join the inviter named by ``code``; lands in their approval queue.

        The inviter is recorded locally as approved (joining was this
        user's explicit choice) but with deny-all sharing rules, so no
        message can be sent until ``set_rules`` enables ``messages`` --
        and the inviter must still approve and enable receiving.
        """
        self._require_enabled()
        invite = self.decode_invite(code)
        if invite["peer_id"] == self.peer_id:
            raise InviteError("cannot join your own invite")
        if invite["expiry"] <= int(self._time()):
            raise InviteError("invite code has expired")
        sock, channel, remote = self._client_handshake(
            host=invite["host"], port=invite["port"], mode="join",
            expected_peer_id=invite["peer_id"],
            expected_public_key=invite["public_key"],
            invite_secret=invite["secret"])
        try:
            channel.send(sock, {"type": "join_request", "peer_id": self.peer_id,
                                "name": self.name})
            reply = channel.recv(sock)
        finally:
            sock.close()
        if reply.get("type") == "error":
            raise self._error_from_reply(reply)
        if reply.get("type") != "join_result":
            raise PeerNetworkError("unexpected reply to join request")
        with self._lock:
            existing = self._peers.get(invite["peer_id"])
            record = {
                "peer_id": invite["peer_id"],
                "public_key": invite["pubkey"],
                "name": _clean_name(remote.get("name"), fallback=invite["name"]),
                "host": invite["host"],
                "port": invite["port"],
                "approved": True,
                "rules": dict(existing["rules"]) if existing else default_rules(),
                "created_at": (existing or {}).get("created_at") or int(self._time()),
                "last_seen": int(self._time()),
            }
            self._peers[invite["peer_id"]] = record
            self._save_peers_locked()
        return {"peer_id": invite["peer_id"], "name": record["name"],
                "host": invite["host"], "port": invite["port"],
                "status": reply.get("status", "pending_approval")}

    # -- approvals and rules -------------------------------------------------

    def approve(self, approval_id, ok=True) -> dict:
        """Approve or reject a pending connect/share request.

        ``approval_id`` is the pending entry's ``id`` (a ``peer_id`` is
        also accepted).  Approving a connect request marks the peer
        approved (rules stay deny-all until ``set_rules``); approving a
        share request switches that one rule on.  Rejecting leaves the
        peer unapproved / the rule off.  Nothing is shared either way by
        this call itself.
        """
        with self._lock:
            entry = None
            for candidate in self._pending:
                if candidate.get("id") == approval_id or \
                        candidate.get("peer_id") == approval_id:
                    entry = candidate
                    break
            if entry is None:
                raise UnknownPeerError(f"no pending approval {approval_id!r}")
            self._pending = [p for p in self._pending if p is not entry]
            peer = self._peers.get(entry.get("peer_id"))
            if peer is not None:
                if entry.get("kind") == "share":
                    if ok and entry.get("resource") in SHARING_RULES:
                        peer["rules"][entry["resource"]] = True
                elif ok:
                    peer["approved"] = True
                else:
                    peer["approved"] = False
            self._save_peers_locked()
            return {"id": entry.get("id"), "peer_id": entry.get("peer_id"),
                    "kind": entry.get("kind"), "approved": bool(ok)}

    def set_rules(self, peer_id: str, rules: dict) -> dict:
        """Merge per-peer sharing rules; returns the peer's full rule set."""
        if not isinstance(rules, dict):
            raise ValueError("rules must be a dict")
        unknown = set(rules) - set(SHARING_RULES)
        if unknown:
            raise ValueError(f"unknown sharing rules: {sorted(unknown)}")
        with self._lock:
            peer = self._peers.get(peer_id)
            if peer is None:
                raise UnknownPeerError(peer_id)
            for rule, value in rules.items():
                peer["rules"][rule] = bool(value)
            self._save_peers_locked()
            return dict(peer["rules"])

    def disconnect(self, peer_id: str) -> bool:
        """Revoke a peer: unapprove it and reset its rules to deny-all.

        Connections are per-message, so there is no live session to drop;
        this is the revocation switch.  Use ``remove_peer`` to forget the
        peer entirely.
        """
        with self._lock:
            peer = self._peers.get(peer_id)
            if peer is None:
                raise UnknownPeerError(peer_id)
            peer["approved"] = False
            peer["rules"] = default_rules()
            self._pending = [p for p in self._pending if p.get("peer_id") != peer_id]
            self._save_peers_locked()
            return True

    # Backwards-friendly alias matching the API wording in the spec.
    disconnect_peer = disconnect

    def remove_peer(self, peer_id: str) -> bool:
        with self._lock:
            if peer_id not in self._peers:
                raise UnknownPeerError(peer_id)
            del self._peers[peer_id]
            self._pending = [p for p in self._pending if p.get("peer_id") != peer_id]
            self._save_peers_locked()
            return True

    # -- sending ---------------------------------------------------------------

    def _approved_peer_for_send(self, peer_id: str) -> dict:
        self._require_enabled()
        with self._lock:
            peer = self._peers.get(peer_id)
            if peer is None:
                raise UnknownPeerError(peer_id)
            if not peer["approved"]:
                raise SharingDeniedError(
                    "peer is not approved; sending is denied by default")
            if not peer["rules"].get("messages"):
                raise SharingDeniedError(
                    "messages sharing rule is off for this peer (deny by default)")
            return dict(peer, rules=dict(peer["rules"]))

    def send_message(self, peer_id: str, text: str) -> dict:
        """Send a text message to an approved peer with ``messages`` on.

        The receiving side independently checks its own approval and
        ``messages`` rule; if it refuses, SharingDeniedError is raised and
        nothing is stored on either side.
        """
        if not isinstance(text, str) or not text or len(text) > _MAX_TEXT_CHARS \
                or "\x00" in text:
            raise ValueError("text must be a non-empty string within the size limit")
        peer = self._approved_peer_for_send(peer_id)
        message_id = uuid.uuid4().hex
        timestamp = int(self._time())
        reply = self._request(peer, {
            "type": "message", "id": message_id, "text": text,
            "timestamp": timestamp,
        })
        if reply.get("type") != "ack" or reply.get("status") != "delivered":
            raise PeerNetworkError("peer did not acknowledge delivery")
        self._append_message({
            "id": message_id, "peer_id": peer_id, "direction": "out",
            "text": text, "timestamp": timestamp,
        })
        return {"id": message_id, "peer_id": peer_id,
                "status": "delivered", "timestamp": timestamp}

    def request_share(self, peer_id: str, resource: str) -> dict:
        """Ask an approved peer to share ``resource`` (queues their approval).

        This MVP never transfers the resource itself; approval only flips
        the peer's rule flag for a future feature.
        """
        if resource not in SHARING_RULES:
            raise ValueError(f"resource must be one of {SHARING_RULES}")
        self._require_enabled()
        with self._lock:
            peer = self._peers.get(peer_id)
            if peer is None:
                raise UnknownPeerError(peer_id)
            if not peer["approved"]:
                raise SharingDeniedError("peer is not approved")
            peer = dict(peer, rules=dict(peer["rules"]))
        reply = self._request(peer, {"type": "share_request", "resource": resource})
        return {"peer_id": peer_id, "resource": resource,
                "status": reply.get("status", "pending_approval")}

    def _request(self, peer: dict, payload: dict) -> dict:
        try:
            public_key = _b64decode(peer["public_key"])
        except ValueError as exc:
            raise PeerNetworkError("stored peer public key is corrupt") from exc
        sock, channel, _remote = self._client_handshake(
            host=peer["host"], port=int(peer["port"]), mode="connect",
            expected_peer_id=peer["peer_id"], expected_public_key=public_key)
        try:
            channel.send(sock, payload)
            reply = channel.recv(sock)
        finally:
            sock.close()
        if reply.get("type") == "error":
            raise self._error_from_reply(reply)
        return reply

    @staticmethod
    def _error_from_reply(reply: dict) -> PeerNetworkError:
        code = reply.get("error", "peer_error")
        message = reply.get("message") or code
        if code in ("invite_expired", "invite_reused", "invite_invalid"):
            return InviteError(message)
        if code == "unknown_peer":
            return UnknownPeerError(message)
        if code in ("not_approved", "sharing_denied"):
            return SharingDeniedError(message)
        return PeerNetworkError(message)

    # -- handshake (client side) ----------------------------------------------

    def _client_handshake(self, host, port, mode, expected_peer_id,
                          expected_public_key, invite_secret=b""):
        ephemeral_private, ephemeral_public = generate_keypair()
        sock = socket.create_connection((host, int(port)), timeout=5.0)
        try:
            sock.settimeout(5.0)
            hello = {
                "v": PROTOCOL_VERSION,
                "type": mode,  # "join" or "connect"
                "peer_id": self.peer_id,
                "pubkey": _b64encode(self._public_key),
                "name": self.name,
                "ephemeral_pubkey": _b64encode(ephemeral_public),
                "listen_port": self._actual_port,
            }
            if mode == "join":
                # Identifies the invite without sending the secret itself;
                # the secret only enters the HKDF input below.
                hello["invite_secret_hash"] = hashlib.sha256(invite_secret).hexdigest()
            _send_plain_json(sock, hello)
            ack = _recv_plain_json(sock)
            if ack.get("type") == "error":
                raise self._error_from_reply(ack)
            if ack.get("type") != "handshake_ack" or ack.get("v") != PROTOCOL_VERSION:
                raise AuthenticationError("unexpected handshake reply")
            if ack.get("peer_id") != expected_peer_id:
                raise AuthenticationError("responder peer_id does not match expectation")
            try:
                responder_public = _b64decode(ack["pubkey"])
                responder_ephemeral = _b64decode(ack["ephemeral_pubkey"])
            except (KeyError, TypeError, ValueError) as exc:
                raise AuthenticationError("malformed handshake reply keys") from exc
            if not hmac.compare_digest(responder_public, expected_public_key):
                raise AuthenticationError("responder public key does not match expectation")
            if len(responder_ephemeral) != 32:
                raise AuthenticationError("bad responder ephemeral key")
            i2r, r2i = _derive_channel_keys(
                mode, self.peer_id, expected_peer_id,
                ephemeral_public, responder_ephemeral,
                _dh(ephemeral_private, responder_ephemeral),
                _dh(self._private_key, responder_public),
                invite_secret if mode == "join" else b"")
            channel = SecureChannel(
                send_key=i2r, recv_key=r2i,
                send_aad=b"foliowick-peer-v1:i2r",
                recv_aad=b"foliowick-peer-v1:r2i")
            return sock, channel, ack
        except BaseException:
            sock.close()
            raise

    # -- server side -------------------------------------------------------------

    def _accept_loop(self):
        listener = self._listener
        while not self._stop.is_set():
            try:
                conn, addr = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_connection, args=(conn, addr),
                             name="foliowick-peer-conn", daemon=True).start()

    def _handle_connection(self, conn: socket.socket, addr) -> None:
        try:
            conn.settimeout(5.0)
            self._serve(conn, addr)
        except (OSError, PeerNetworkError, ConnectionError, ValueError):
            # Includes tampered frames, unknown peers and bad invites:
            # the connection is simply dropped, nothing is stored/shared.
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _serve(self, conn: socket.socket, addr) -> None:
        hello = _recv_plain_json(conn)
        mode = hello.get("type")
        if hello.get("v") != PROTOCOL_VERSION or mode not in ("join", "connect"):
            _send_plain_json(conn, {"type": "error", "error": "bad_handshake",
                                    "message": "unsupported handshake"})
            return
        try:
            peer_public = _b64decode(hello["pubkey"])
            peer_ephemeral = _b64decode(hello["ephemeral_pubkey"])
            listen_port = int(hello.get("listen_port") or DEFAULT_PORT)
        except (KeyError, TypeError, ValueError):
            _send_plain_json(conn, {"type": "error", "error": "bad_handshake",
                                    "message": "malformed handshake keys"})
            return
        peer_id = hello.get("peer_id")
        if len(peer_public) != 32 or len(peer_ephemeral) != 32 \
                or peer_id != fingerprint(peer_public) or peer_id == self.peer_id \
                or not (1 <= listen_port <= 65535):
            _send_plain_json(conn, {"type": "error", "error": "bad_handshake",
                                    "message": "peer identity does not match its key"})
            return
        peer_name = _clean_name(hello.get("name"))

        invite_secret = b""
        invite_record = None
        if mode == "join":
            invite_record, invite_secret, error = self._lookup_invite(
                hello.get("invite_secret_hash"))
            if error is not None:
                _send_plain_json(conn, error)
                return
        else:  # connect: known + approved peers only
            with self._lock:
                known = self._peers.get(peer_id)
                known = dict(known) if known else None
            if known is None or not hmac.compare_digest(
                    _b64decode(known["public_key"]) if known["public_key"] else b"",
                    peer_public):
                _send_plain_json(conn, {"type": "error", "error": "unknown_peer",
                                        "message": "unknown peer"})
                return
            if not known["approved"]:
                _send_plain_json(conn, {"type": "error", "error": "not_approved",
                                        "message": "peer not approved yet"})
                return

        ephemeral_private, ephemeral_public = generate_keypair()
        _send_plain_json(conn, {
            "v": PROTOCOL_VERSION,
            "type": "handshake_ack",
            "peer_id": self.peer_id,
            "pubkey": _b64encode(self._public_key),
            "name": self.name,
            "ephemeral_pubkey": _b64encode(ephemeral_public),
        })
        i2r, r2i = _derive_channel_keys(
            mode, peer_id, self.peer_id, peer_ephemeral, ephemeral_public,
            _dh(ephemeral_private, peer_ephemeral),
            _dh(self._private_key, peer_public),
            invite_secret if mode == "join" else b"")
        channel = SecureChannel(
            send_key=r2i, recv_key=i2r,
            send_aad=b"foliowick-peer-v1:r2i",
            recv_aad=b"foliowick-peer-v1:i2r")

        # First AEAD frame proves possession of the static private key
        # (and, for join, of the invite secret).  Tampering raises here.
        request = channel.recv(conn)
        if mode == "join":
            self._serve_join(channel, conn, request, peer_id, peer_public,
                             peer_name, addr[0], listen_port, invite_record)
        else:
            self._serve_request(channel, conn, request, peer_id, peer_name,
                                addr[0], listen_port)

    def _lookup_invite(self, secret_hash):
        """Return (record, secret, error_reply) for a join attempt."""
        if not isinstance(secret_hash, str):
            return None, b"", {"type": "error", "error": "invite_invalid",
                               "message": "invite not recognised"}
        with self._lock:
            for invite in self._invites:
                if hmac.compare_digest(invite.get("secret_hash", ""), secret_hash):
                    if invite.get("used"):
                        return None, b"", {"type": "error", "error": "invite_reused",
                                           "message": "invite code already used"}
                    if int(invite.get("expiry") or 0) <= int(self._time()):
                        return None, b"", {"type": "error", "error": "invite_expired",
                                           "message": "invite code has expired"}
                    try:
                        secret = _b64decode(invite["secret"])
                    except (KeyError, TypeError, ValueError):
                        break
                    return invite, secret, None
        return None, b"", {"type": "error", "error": "invite_invalid",
                           "message": "invite not recognised"}

    def _serve_join(self, channel, conn, request, peer_id, peer_public,
                    peer_name, host, listen_port, invite_record):
        if request.get("type") != "join_request" or request.get("peer_id") != peer_id:
            channel.send(conn, {"type": "error", "error": "bad_request",
                                "message": "expected join_request"})
            return
        with self._lock:
            # Consume the invite only now that the joiner has proved
            # possession of the secret + static key over the AEAD channel.
            invite_record["used"] = True
            invite_record["secret"] = None  # wipe; hash retained for reuse checks
            self._save_invites_locked()

            existing = self._peers.get(peer_id)
            already_approved = bool(existing and existing["approved"]
                                    and existing["public_key"] == _b64encode(peer_public))
            self._peers[peer_id] = {
                "peer_id": peer_id,
                "public_key": _b64encode(peer_public),
                "name": peer_name,
                "host": host,
                "port": listen_port,
                "approved": already_approved,
                "rules": dict(existing["rules"]) if existing else default_rules(),
                "created_at": (existing or {}).get("created_at") or int(self._time()),
                "last_seen": int(self._time()),
            }
            if not already_approved and not any(
                    p.get("kind") == "connect" and p.get("peer_id") == peer_id
                    for p in self._pending):
                self._pending.append({
                    "id": uuid.uuid4().hex,
                    "kind": "connect",
                    "peer_id": peer_id,
                    "name": peer_name,
                    "host": host,
                    "port": listen_port,
                    "created_at": int(self._time()),
                })
            self._save_peers_locked()
        channel.send(conn, {
            "type": "join_result",
            "peer_id": self.peer_id,
            "status": "approved" if already_approved else "pending_approval",
        })

    def _serve_request(self, channel, conn, request, peer_id, peer_name,
                       host, listen_port):
        with self._lock:
            peer = self._peers.get(peer_id)
            if peer is None or not peer["approved"]:
                channel.send(conn, {"type": "error", "error": "not_approved",
                                    "message": "peer not approved"})
                return
            peer["host"] = host
            peer["port"] = listen_port
            peer["name"] = peer_name
            peer["last_seen"] = int(self._time())
            rules = dict(peer["rules"])
            self._save_peers_locked()

        kind = request.get("type")
        if kind == "ping":
            channel.send(conn, {"type": "pong", "peer_id": self.peer_id})
            return
        if kind == "share_request":
            resource = request.get("resource")
            if resource not in SHARING_RULES:
                channel.send(conn, {"type": "error", "error": "bad_request",
                                    "message": "unknown resource"})
                return
            with self._lock:
                if not any(p.get("kind") == "share" and p.get("peer_id") == peer_id
                           and p.get("resource") == resource for p in self._pending):
                    self._pending.append({
                        "id": uuid.uuid4().hex,
                        "kind": "share",
                        "peer_id": peer_id,
                        "name": peer_name,
                        "resource": resource,
                        "created_at": int(self._time()),
                    })
                    self._save_peers_locked()
            # Queue only: no data is shared by this protocol, ever.
            channel.send(conn, {"type": "share_result", "status": "pending_approval",
                                "resource": resource})
            return
        if kind != "message":
            channel.send(conn, {"type": "error", "error": "bad_request",
                                "message": "unsupported request type"})
            return
        if not rules.get("messages"):
            channel.send(conn, {"type": "error", "error": "sharing_denied",
                                "message": "messages sharing rule is off"})
            return
        text = request.get("text")
        if not isinstance(text, str) or not text or len(text) > _MAX_TEXT_CHARS \
                or "\x00" in text:
            channel.send(conn, {"type": "error", "error": "bad_request",
                                "message": "invalid message text"})
            return
        message_id = request.get("id")
        if not isinstance(message_id, str) or not message_id:
            message_id = uuid.uuid4().hex
        timestamp = request.get("timestamp")
        if not isinstance(timestamp, int):
            timestamp = int(self._time())
        self._append_message({
            "id": message_id, "peer_id": peer_id, "direction": "in",
            "text": text, "timestamp": timestamp,
        })
        channel.send(conn, {"type": "ack", "id": message_id, "status": "delivered"})


# --------------------------------------------------------------------------
# Module-level API (thin wrappers over a lazily created default node)
# --------------------------------------------------------------------------

_default_node = None
_default_lock = threading.Lock()


def _default() -> PeerNetwork:
    global _default_node
    with _default_lock:
        if _default_node is None:
            _default_node = PeerNetwork()
        return _default_node


def status() -> dict:
    return _default().status()


def set_enabled(enabled: bool) -> dict:
    return _default().set_enabled(enabled)


def create_invite(name=None, host="127.0.0.1") -> str:
    return _default().create_invite(name, host)


def join(code: str) -> dict:
    return _default().join(code)


def approve(approval_id, ok=True) -> dict:
    return _default().approve(approval_id, ok)


def set_rules(peer_id: str, rules: dict) -> dict:
    return _default().set_rules(peer_id, rules)


def send_message(peer_id: str, text: str) -> dict:
    return _default().send_message(peer_id, text)


def disconnect(peer_id: str) -> bool:
    return _default().disconnect(peer_id)


def remove_peer(peer_id: str) -> bool:
    return _default().remove_peer(peer_id)


def list_discovered() -> list:
    return _default().list_discovered()


def list_peers() -> list:
    return _default().list_peers()


def list_pending() -> list:
    return _default().list_pending()
