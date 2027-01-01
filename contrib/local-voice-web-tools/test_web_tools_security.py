"""Security regression tests for the local web-tools URL boundary."""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import hermes_web_tools_server as server  # noqa: E402


def _dns_record(address: str):
    return (2, 1, 6, "", (address, 443))


class SafeUrlTests(unittest.TestCase):
    def test_rejects_local_and_private_ip_literals(self):
        for url in (
            "http://127.0.0.1/admin",
            "http://10.0.0.8/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/",
            "http://localhost/",
            "http://router.local/",
        ):
            with self.subTest(url=url):
                self.assertIsNone(server._safe_url(url))

    def test_rejects_hostname_resolving_to_private_address(self):
        with patch.object(server.socket, "getaddrinfo", return_value=[_dns_record("10.1.2.3")]):
            self.assertIsNone(server._safe_url("https://internal.example/path"))

    def test_rejects_mixed_public_and_private_dns_answers(self):
        with patch.object(
            server.socket,
            "getaddrinfo",
            return_value=[_dns_record("8.8.8.8"), _dns_record("192.168.1.20")],
        ):
            self.assertIsNone(server._safe_url("https://mixed.example/"))

    def test_accepts_hostname_with_only_public_dns_answers(self):
        with patch.object(server.socket, "getaddrinfo", return_value=[_dns_record("8.8.8.8")]):
            self.assertEqual(
                server._safe_url("https://public.example/article"),
                "https://public.example/article",
            )

    def test_rejects_dns_resolution_errors(self):
        with patch.object(server.socket, "getaddrinfo", side_effect=OSError("no DNS")):
            self.assertIsNone(server._safe_url("https://unresolved.example/"))

    def test_rejects_credentials_and_malformed_ports(self):
        self.assertIsNone(server._safe_url("https://user:pass@example.com/"))
        self.assertIsNone(server._safe_url("https://example.com:99999/"))
        self.assertIsNone(server._safe_url("file:///etc/passwd"))


if __name__ == "__main__":
    unittest.main()
