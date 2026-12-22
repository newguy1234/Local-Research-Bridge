"""Tests for peer_network.py (stdlib unittest, loopback only).

Run from the peer-network directory:
    python3 -m unittest discover -s tests -v
"""

import base64
import json
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import peer_network as pn


def b64url_decode(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def b64url_encode(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


class CryptoVectorTests(unittest.TestCase):
    def test_x25519_rfc7748_section_6_1(self):
        alice_priv = bytes.fromhex(
            "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
        alice_pub = bytes.fromhex(
            "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a")
        bob_priv = bytes.fromhex(
            "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
        bob_pub = bytes.fromhex(
            "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f")
        shared = bytes.fromhex(
            "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742")
        self.assertEqual(pn.x25519_public_key(alice_priv), alice_pub)
        self.assertEqual(pn.x25519_public_key(bob_priv), bob_pub)
        self.assertEqual(pn.x25519(alice_priv, bob_pub), shared)
        self.assertEqual(pn.x25519(bob_priv, alice_pub), shared)

    def test_chacha20_poly1305_rfc8439_section_2_8_2(self):
        key = bytes.fromhex(
            "808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f")
        nonce = bytes.fromhex("070000004041424344454647")
        aad = bytes.fromhex("50515253c0c1c2c3c4c5c6c7")
        plaintext = (
            b"Ladies and Gentlemen of the class of '99: If I could offer you "
            b"only one tip for the future, sunscreen would be it.")
        expected = bytes.fromhex(
            "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6"
            "3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36"
            "92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc"
            "3ff4def08e4b7a9de576d26586cec64b6116"
            "1ae10b594f09e26a7e902ecbd0600691")  # ciphertext || tag
        sealed = pn.chacha20_poly1305_encrypt(key, nonce, plaintext, aad)
        self.assertEqual(sealed, expected)
        self.assertEqual(pn.chacha20_poly1305_decrypt(key, nonce, sealed, aad),
                         plaintext)

    def test_poly1305_rfc8439_section_2_5_2(self):
        key = bytes.fromhex(
            "85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b")
        tag = pn.poly1305_mac(b"Cryptographic Forum Research Group", key)
        self.assertEqual(tag.hex(), "a8061dc1305136c6c22b8baf0c0127a9")

    def test_hkdf_sha256_rfc5869_case_1(self):
        okm = pn.hkdf_sha256(
            ikm=b"\x0b" * 22,
            salt=bytes.fromhex("000102030405060708090a0b0c"),
            info=bytes.fromhex("f0f1f2f3f4f5f6f7f8f9"),
            length=42)
        self.assertEqual(
            okm.hex(),
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5"
            "bf34007208d5b887185865")

    def test_aead_tamper_rejected(self):
        key, nonce = bytes(range(32)), bytes(range(12))
        sealed = bytearray(pn.chacha20_poly1305_encrypt(key, nonce, b"hello", b"aad"))
        for index in (0, len(sealed) - 1):  # ciphertext bit and tag bit
            tampered = bytearray(sealed)
            tampered[index] ^= 0x01
            with self.assertRaises(pn.AuthenticationError):
                pn.chacha20_poly1305_decrypt(key, nonce, bytes(tampered), b"aad")
        with self.assertRaises(pn.AuthenticationError):
            pn.chacha20_poly1305_decrypt(key, nonce, bytes(sealed), b"wrong-aad")


class SecureChannelTests(unittest.TestCase):
    def _pair(self):
        i2r, r2i = bytes(range(32)), bytes(range(32, 64))
        sender = pn.SecureChannel(i2r, r2i, b"i2r", b"r2i")
        receiver = pn.SecureChannel(r2i, i2r, b"r2i", b"i2r")
        return sender, receiver

    def test_frame_roundtrip_and_counter_nonces(self):
        sender, receiver = self._pair()
        first = sender.encrypt_frame({"type": "message", "text": "one"})
        second = sender.encrypt_frame({"type": "message", "text": "two"})
        self.assertNotEqual(first, second)
        self.assertEqual(receiver.decrypt_frame(first)["text"], "one")
        self.assertEqual(receiver.decrypt_frame(second)["text"], "two")

    def test_tampered_frame_rejected(self):
        sender, receiver = self._pair()
        frame = bytearray(sender.encrypt_frame({"type": "message", "text": "hi"}))
        frame[-1] ^= 0x01
        with self.assertRaises(pn.AuthenticationError):
            receiver.decrypt_frame(bytes(frame))

    def test_replayed_frame_rejected(self):
        sender, receiver = self._pair()
        frame = sender.encrypt_frame({"type": "message", "text": "hi"})
        receiver.decrypt_frame(frame)
        with self.assertRaises(pn.AuthenticationError):
            receiver.decrypt_frame(frame)


class NodeTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._nodes = []
        self._counter = 0

    def tearDown(self):
        for node in self._nodes:
            node.close()

    def make_node(self, name, enable=True, **kwargs):
        self._counter += 1
        kwargs.setdefault("port", 0)  # ephemeral; production default is 8795
        kwargs.setdefault("bind_host", "127.0.0.1")
        kwargs.setdefault("enable_discovery", False)
        node = pn.PeerNetwork(
            data_dir=Path(self._tmp.name) / f"node{self._counter}",
            name=name, **kwargs)
        self._nodes.append(node)
        if enable:
            node.set_enabled(True)
        return node

    def joined_pair(self):
        """Alice invites, Bob joins; Bob is pending approval on Alice."""
        alice = self.make_node("Alice")
        bob = self.make_node("Bob")
        code = alice.create_invite("Alice", host="127.0.0.1")
        result = bob.join(code)
        return alice, bob, code, result

    def approved_pair(self):
        alice, bob, code, _ = self.joined_pair()
        alice.approve(alice.list_pending()[0]["id"], True)
        alice.set_rules(bob.peer_id, {"messages": True})
        bob.set_rules(alice.peer_id, {"messages": True})
        return alice, bob, code


class NodeBehaviourTests(NodeTestCase):
    def test_default_off_and_identity_privacy(self):
        node = self.make_node("Alice", enable=False)
        self.assertFalse(node.status()["enabled"])
        self.assertEqual(pn.DEFAULT_PORT, 8795)
        with self.assertRaises(pn.DisabledError):
            node.create_invite("Alice", host="127.0.0.1")
        with self.assertRaises(pn.DisabledError):
            node.join("whatever")
        with self.assertRaises(pn.DisabledError):
            node.send_message("0" * 64, "hi")

        identity = json.loads(
            (node.data_dir / "identity.json").read_text(encoding="utf-8"))
        self.assertEqual(node.peer_id, pn.fingerprint(node.public_key))
        self.assertEqual(identity["peer_id"], node.peer_id)
        # The private key must never appear in API output.
        self.assertNotIn(identity["private_key"], json.dumps(node.status()))
        self.assertNotIn("private", json.dumps(node.status()))

        # Identity persists across restarts.
        again = pn.PeerNetwork(data_dir=node.data_dir, name="Alice",
                               port=0, bind_host="127.0.0.1",
                               enable_discovery=False)
        self.assertEqual(again.peer_id, node.peer_id)

    def test_invite_format_expiry_and_tamper(self):
        alice = self.make_node("Alice")
        bob = self.make_node("Bob")
        before = int(time.time())
        code = alice.create_invite("Alice", host="127.0.0.1")
        payload = json.loads(b64url_decode(code))
        self.assertEqual(
            set(payload),
            {"v", "peer_id", "pubkey", "host", "port", "secret", "expiry", "name"})
        self.assertEqual(payload["v"], 1)
        self.assertEqual(payload["peer_id"], alice.peer_id)
        self.assertEqual(b64url_decode(payload["pubkey"]), alice.public_key)
        self.assertEqual(payload["port"], alice.actual_port)
        self.assertAlmostEqual(payload["expiry"] - before, 24 * 60 * 60, delta=5)

        expired = dict(payload, expiry=before - 1)
        with self.assertRaises(pn.InviteError):
            bob.join(b64url_encode(json.dumps(expired).encode()))
        mismatched = dict(payload, peer_id="0" * 64)
        with self.assertRaises(pn.InviteError):
            bob.join(b64url_encode(json.dumps(mismatched).encode()))
        with self.assertRaises(pn.InviteError):
            bob.join("not-an-invite!!!")

    def test_two_node_loopback_deny_by_default_then_message_roundtrip(self):
        alice, bob, _code, result = self.joined_pair()
        self.assertEqual(result["status"], "pending_approval")

        pending = alice.list_pending()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["kind"], "connect")
        self.assertEqual(pending[0]["peer_id"], bob.peer_id)

        alice_view = alice.list_peers()[0]
        self.assertFalse(alice_view["approved"])
        self.assertEqual(alice_view["rules"], pn.default_rules())
        self.assertEqual(bob.list_peers()[0]["rules"], pn.default_rules())

        # Deny by default: neither side can send before approval + rules.
        with self.assertRaises(pn.SharingDeniedError):
            alice.send_message(bob.peer_id, "too soon")
        bob.set_rules(alice.peer_id, {"messages": True})
        with self.assertRaises(pn.SharingDeniedError):  # Alice has not approved
            bob.send_message(alice.peer_id, "too soon")

        alice.approve(pending[0]["id"], True)
        self.assertEqual(alice.list_pending(), [])
        with self.assertRaises(pn.SharingDeniedError):  # Alice's rule still off
            bob.send_message(alice.peer_id, "still too soon")
        self.assertEqual(alice.list_messages(), [])
        self.assertEqual(bob.list_messages(), [])

        alice.set_rules(bob.peer_id, {"messages": True})
        sent = bob.send_message(alice.peer_id, "hello alice")
        self.assertEqual(sent["status"], "delivered")
        incoming = alice.list_messages()
        self.assertEqual(len(incoming), 1)
        self.assertEqual(incoming[0]["direction"], "in")
        self.assertEqual(incoming[0]["peer_id"], bob.peer_id)
        self.assertEqual(incoming[0]["text"], "hello alice")
        self.assertEqual(bob.list_messages()[0]["direction"], "out")
        self.assertTrue((alice.data_dir / "messages.jsonl").exists())
        self.assertTrue((alice.data_dir / "peers.json").exists())

        alice.send_message(bob.peer_id, "hello bob")
        self.assertEqual(bob.list_messages()[-1]["text"], "hello bob")

    def test_invite_reuse_rejected(self):
        alice, bob, code, _ = self.joined_pair()
        with self.assertRaises(pn.InviteError):
            bob.join(code)
        carol = self.make_node("Carol")
        with self.assertRaises(pn.InviteError):
            carol.join(code)
        self.assertEqual(len(alice.list_pending()), 1)  # only Bob's request

    def test_unknown_peer_rejected(self):
        alice = self.make_node("Alice")
        carol = self.make_node("Carol")
        with self.assertRaises(pn.UnknownPeerError):
            carol.send_message(alice.peer_id, "hi")
        with self.assertRaises(pn.UnknownPeerError):
            alice.set_rules(carol.peer_id, {"messages": True})

        # Raw handshake from an unknown peer is refused by the server.
        _priv, eph_pub = pn.generate_keypair()
        with socket.create_connection(("127.0.0.1", alice.actual_port),
                                      timeout=5) as sock:
            pn._send_plain_json(sock, {
                "v": 1, "type": "connect", "peer_id": carol.peer_id,
                "pubkey": pn._b64encode(carol.public_key), "name": "Carol",
                "ephemeral_pubkey": pn._b64encode(eph_pub),
                "listen_port": carol.actual_port,
            })
            reply = pn._recv_plain_json(sock)
        self.assertEqual(reply["type"], "error")
        self.assertEqual(reply["error"], "unknown_peer")
        self.assertEqual(alice.list_peers(), [])
        self.assertEqual(alice.list_messages(), [])

    def test_tampered_wire_frame_rejected_and_not_stored(self):
        alice, bob, _code = self.approved_pair()
        bob.send_message(alice.peer_id, "genuine")
        self.assertEqual(len(alice.list_messages()), 1)

        sock, channel, _ack = bob._client_handshake(
            host="127.0.0.1", port=alice.actual_port, mode="connect",
            expected_peer_id=alice.peer_id,
            expected_public_key=alice.public_key)
        frame = bytearray(channel.encrypt_frame(
            {"type": "message", "id": "forged", "text": "forged",
             "timestamp": int(time.time())}))
        frame[-1] ^= 0x01
        pn._send_raw_frame(sock, bytes(frame))
        sock.close()
        time.sleep(0.3)
        self.assertEqual([m["text"] for m in alice.list_messages()], ["genuine"])

        # The node is unharmed and still accepts genuine messages.
        bob.send_message(alice.peer_id, "still works")
        self.assertEqual(alice.list_messages()[-1]["text"], "still works")

    def test_share_request_queues_and_shares_nothing(self):
        alice, bob, _code = self.approved_pair()
        result = bob.request_share(alice.peer_id, "notes")
        self.assertEqual(result["status"], "pending_approval")
        pending = alice.list_pending()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["kind"], "share")
        self.assertEqual(pending[0]["resource"], "notes")
        # Nothing auto-shared: the rule is still off until Alice approves.
        self.assertFalse(alice.list_peers()[0]["rules"]["notes"])
        alice.approve(pending[0]["id"], False)
        self.assertFalse(alice.list_peers()[0]["rules"]["notes"])

        bob.request_share(alice.peer_id, "paper_metadata")
        alice.approve(alice.list_pending()[0]["id"], True)
        self.assertTrue(alice.list_peers()[0]["rules"]["paper_metadata"])

    def test_disconnect_remove_and_rule_validation(self):
        alice, bob, _code = self.approved_pair()
        with self.assertRaises(ValueError):
            alice.set_rules(bob.peer_id, {"everything": True})
        alice.disconnect(bob.peer_id)
        record = alice.list_peers()[0]
        self.assertFalse(record["approved"])
        self.assertEqual(record["rules"], pn.default_rules())
        with self.assertRaises(pn.SharingDeniedError):
            alice.send_message(bob.peer_id, "hi")
        # Bob's sends are now refused by Alice too (no longer approved).
        with self.assertRaises(pn.SharingDeniedError):
            bob.send_message(alice.peer_id, "hi")

        self.assertTrue(alice.remove_peer(bob.peer_id))
        self.assertEqual(alice.list_peers(), [])
        with self.assertRaises(pn.UnknownPeerError):
            alice.remove_peer(bob.peer_id)

    def test_peers_rules_and_messages_persist(self):
        alice, bob, _code = self.approved_pair()
        bob.send_message(alice.peer_id, "remember me")
        alice.close()
        reopened = pn.PeerNetwork(data_dir=alice.data_dir, name="Alice",
                                  port=0, bind_host="127.0.0.1",
                                  enable_discovery=False)
        self._nodes.append(reopened)
        self.assertFalse(reopened.status()["enabled"])  # still opt-in
        record = reopened.list_peers()[0]
        self.assertEqual(record["peer_id"], bob.peer_id)
        self.assertTrue(record["approved"])
        self.assertTrue(record["rules"]["messages"])
        self.assertFalse(record["rules"]["notes"])
        self.assertEqual(reopened.list_messages()[0]["text"], "remember me")

    def test_udp_discovery_announce(self):
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.bind(("127.0.0.1", 0))
        discovery_port = probe.getsockname()[1]
        probe.close()

        node = self.make_node("Alice", enable_discovery=True,
                              discovery_port=discovery_port,
                              discovery_interval=0.1)
        self.assertTrue(node.status()["discovery_enabled"])
        announce = json.dumps({"peer_id": "a" * 64, "name": "Carol",
                               "port": 8795}).encode()
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                for _ in range(20):
                    sender.sendto(announce, ("127.0.0.1", discovery_port))
                    sender.sendto(b"garbage", ("127.0.0.1", discovery_port))
                    if node.list_discovered():
                        break
                    time.sleep(0.1)
        except PermissionError:
            # Some sandboxed VMs forbid UDP sends entirely (EPERM); the
            # receiving/parsing path is then exercised directly.  On a
            # normal machine the real datagram path above is what runs.
            node._handle_announce(b"garbage", ("127.0.0.1", discovery_port))
            node._handle_announce(announce, ("127.0.0.1", discovery_port))
        discovered = node.list_discovered()
        self.assertEqual(len(discovered), 1)
        self.assertEqual(discovered[0]["name"], "Carol")
        self.assertEqual(discovered[0]["port"], 8795)
        self.assertEqual(discovered[0]["host"], "127.0.0.1")

        listening_port = node.actual_port
        node.set_enabled(False)
        self.assertEqual(node.list_discovered(), [])
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", listening_port), timeout=1)


if __name__ == "__main__":
    unittest.main()
