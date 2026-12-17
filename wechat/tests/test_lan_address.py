"""Interface selection and startup tests without opening any network sockets."""
import argparse
import contextlib
import errno
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server


def nic(name="WLAN", kind="Wireless80211", ip="192.168.0.100", gateway="192.168.0.1"):
    return dict(name=name, type=kind, ip=ip, mask="255.255.255.0", gateway=gateway)


class LanAddressTest(unittest.TestCase):
    def select(self, *interfaces):
        with patch.object(sys, "platform", "win32"), patch.object(
                server, "windows_lan_interfaces", return_value=interfaces):
            return server.select_lan_ip()

    def test_wifi_first_and_ethernet_fallback(self):
        wired = nic("Realtek PCIe", "Ethernet", "10.1.2.3", "10.1.2.1")
        self.assertEqual(self.select(wired, nic()), "192.168.0.100")
        self.assertEqual(self.select(nic(), wired), "192.168.0.100")
        self.assertEqual(self.select(wired), "10.1.2.3")

    def test_ignore_virtual_interfaces_and_mismatched_gateways(self):
        self.assertIsNone(self.select(
            nic("VMware Network Adapter VMnet8", "Ethernet"),
            nic("vEthernet (WSL)", "Ethernet"),
            nic("VPN", "Ethernet"),
            nic("labremote", "53"),
            nic(gateway="0.0.0.0"),
            nic(gateway="10.0.0.1"),
            nic(ip="198.18.0.1", gateway="198.18.0.2"),
        ))
        self.assertIsNone(self.select())

    def test_query_failure_does_not_expose_other_interfaces(self):
        with patch.object(sys, "platform", "win32"), patch.object(
                server, "windows_lan_interfaces", side_effect=subprocess.TimeoutExpired("query", 8)):
            self.assertIsNone(server.select_lan_ip())

    def test_manual_address(self):
        for ip in ["0.0.0.0", "127.0.0.1", "localhost", "172.32.1.1", "8.8.8.8", "::1", "10.0.0.999"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                server.lan_ip(ip)
        self.assertEqual(server.lan_ip("172.31.45.1"), "172.31.45.1")

    def test_occupied_port_keeps_existing_service(self):
        local, remote = MagicMock(server_port=51725), MagicMock()
        busy = OSError(errno.EADDRINUSE, "occupied")
        with patch.object(sys, "argv", ["server.py", "--lan", "--panel"]), \
                patch.object(server, "select_lan_ip", return_value="192.168.0.100"), \
                patch.object(server, "Bridge", side_effect=[busy, local, remote]) as bridge, \
                patch.object(server.threading, "Thread"), patch.object(server, "pairing_panel") as panel, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            server.main()
            self.assertEqual(bridge.call_args_list[1].kwargs, {"port": 0})
            self.assertEqual(bridge.call_args.args[:2], ("192.168.0.100", 51725))
            panel.assert_called_once_with(local, remote)
            self.assertIn("192.168.0.100:51725", out.getvalue())

    def test_single_authenticated_phone_listener(self):
        for args, expected in [([], None), (["--lan"], "192.168.0.100"),
                               (["--lan-ip", "10.9.8.7"], "10.9.8.7")]:
            local, remote = MagicMock(server_port=8770), MagicMock()
            with self.subTest(args=args), patch.object(sys, "argv", ["server.py", *args]), \
                    patch.object(server, "select_lan_ip", return_value="192.168.0.100") as select, \
                    patch.object(server, "Bridge", side_effect=[local, remote]) as bridge, \
                    patch.object(server.threading, "Thread"), contextlib.redirect_stdout(io.StringIO()) as out:
                server.main()
                self.assertEqual(select.call_count, int("--lan" in args))
                self.assertEqual(bridge.call_count, 2 if expected else 1)
                self.assertEqual(bridge.call_args_list[0].kwargs, {"port": 8770})
                if expected:
                    host, port, code = bridge.call_args.args
                    self.assertEqual((host, port), (expected, 8770))
                    self.assertRegex(code, r"^\d{10}$")
                    self.assertIn(f"http://{host}:{port}", out.getvalue())
                    remote.server_close.assert_called_once()
                local.server_close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
