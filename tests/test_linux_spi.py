"""rl_hardware.linux_spi: one spidev ioctl per transfer, built by hand from linux/spi/spidev.h.

The ioctl itself is replaced by a loopback that reads the request as the kernel would, so the struct's
layout, the request numbers and the buffers are checked without an SPI controller.
"""

import ctypes
import os
import struct
import sys

import pytest

from rl_hardware.spi import SpiDevice, SpiError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="spidev is Linux's")

linux_spi = pytest.importorskip("rl_hardware.linux_spi")
fcntl = pytest.importorskip("fcntl")

SPI_IOC_MESSAGE_1 = 0x40206B00  # _IOW('k', 0, char[32])
SPI_IOC_WR_MODE = 0x40016B01
SPI_IOC_RD_MODE = 0x80016B01
SPI_IOC_WR_BITS_PER_WORD = 0x40016B03
SPI_IOC_RD_BITS_PER_WORD = 0x80016B03
TRANSFER = struct.Struct("<QQIIHBBBBBB")  # struct spi_ioc_transfer, 32 bytes


class Kernel:
    """An spidev that echoes each byte plus one, records each request, and keeps mode and bits."""

    def __init__(self, mode_back=0, bits_back=8):
        self.calls = []
        self.transfers = []
        self.settings = {}
        self.mode_back = mode_back
        self.bits_back = bits_back

    def ioctl(self, fd, request, arg, mutate_flag=True):
        self.calls.append(request)
        if request == SPI_IOC_MESSAGE_1:
            raw = bytes(arg)
            assert len(raw) == TRANSFER.size
            tx, rx, length, speed, delay, bits, cs_change, *_ = TRANSFER.unpack(raw)
            data = ctypes.string_at(tx, length)
            ctypes.memmove(rx, bytes((b + 1) & 0xFF for b in data), length)
            self.transfers.append((data, speed, delay, bits, cs_change))
            return 0
        if request in (SPI_IOC_WR_MODE, SPI_IOC_WR_BITS_PER_WORD):
            self.settings[request] = bytes(arg)[0]
            return 0
        if request == SPI_IOC_RD_MODE:
            arg[0] = self.mode_back
            return 0
        if request == SPI_IOC_RD_BITS_PER_WORD:
            arg[0] = self.bits_back
            return 0
        raise OSError(25, "Inappropriate ioctl for device")


@pytest.fixture
def spidev(tmp_path, monkeypatch):
    (tmp_path / "spidev0.1").write_bytes(b"")
    kernel = Kernel()
    monkeypatch.setattr(fcntl, "ioctl", kernel.ioctl)
    kernel.dev_dir = str(tmp_path)
    return kernel


def test_the_request_number_is_one_32_byte_transfer_written_to_the_driver():
    assert linux_spi.SPI_IOC_MESSAGE_1 == SPI_IOC_MESSAGE_1
    assert ctypes.sizeof(linux_spi.SpiTransfer) == 32


def test_the_transfer_struct_has_spidev_h_s_layout():
    transfer = linux_spi.SpiTransfer
    assert (transfer.tx_buf.offset, transfer.rx_buf.offset, transfer.len.offset) == (0, 8, 16)
    assert (transfer.speed_hz.offset, transfer.delay_usecs.offset) == (20, 24)
    assert (transfer.bits_per_word.offset, transfer.cs_change.offset) == (26, 27)
    assert (transfer.tx_nbits.offset, transfer.rx_nbits.offset) == (28, 29)
    assert (transfer.word_delay_usecs.offset, transfer.pad.offset) == (30, 31)


def test_opening_sets_mode_0_and_8_bits(spidev):
    with linux_spi.LinuxSpiDevice(0, 1, dev_dir=spidev.dev_dir) as spi:
        assert isinstance(spi, SpiDevice)
    assert spidev.settings == {SPI_IOC_WR_MODE: 0, SPI_IOC_WR_BITS_PER_WORD: 8}


def test_a_transfer_is_one_ioctl_with_its_rate_and_delay_and_returns_what_came_back(spidev):
    with linux_spi.LinuxSpiDevice(0, 1, dev_dir=spidev.dev_dir) as spi:
        assert spi.transfer(bytes([16, 0x31, 2, 0]), speed_hz=300_000, delay_us=40) == bytes(
            [17, 0x32, 3, 1]
        )
    assert spidev.transfers == [(bytes([16, 0x31, 2, 0]), 300_000, 40, 8, 0)]


def test_an_empty_transfer_sends_nothing(spidev):
    with linux_spi.LinuxSpiDevice(0, 1, dev_dir=spidev.dev_dir) as spi:
        assert spi.transfer(b"", speed_hz=300_000) == b""
    assert spidev.transfers == []


def test_a_controller_that_does_not_keep_mode_0_is_refused(spidev):
    spidev.mode_back = 3
    with pytest.raises(SpiError, match="mode"):
        linux_spi.LinuxSpiDevice(0, 1, dev_dir=spidev.dev_dir)


def test_a_missing_device_says_to_load_the_spidev_module(tmp_path):
    """The device file comes from the device tree whether or not the pins are muxed to SPI, so its
    absence means the driver or the controller, not jetson-io."""
    with pytest.raises(SpiError, match=r"spidev0\.1.*modprobe spidev"):
        linux_spi.LinuxSpiDevice(0, 1, dev_dir=str(tmp_path))


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root opens anything")
def test_a_device_nobody_may_open_says_to_join_the_gpio_group(tmp_path):
    path = tmp_path / "spidev0.1"
    path.write_bytes(b"")
    path.chmod(0)
    with pytest.raises(SpiError, match="gpio"):
        linux_spi.LinuxSpiDevice(0, 1, dev_dir=str(tmp_path))


def test_a_file_that_is_not_an_spi_device_is_refused_and_closed(tmp_path):
    (tmp_path / "spidev0.1").write_bytes(b"")
    before = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None
    with pytest.raises(SpiError, match="not an SPI device"):
        linux_spi.LinuxSpiDevice(0, 1, dev_dir=str(tmp_path))
    if before is not None:
        assert len(os.listdir("/proc/self/fd")) == before


def test_a_closed_device_refuses_transfers_and_closing_twice_is_harmless(spidev):
    spi = linux_spi.LinuxSpiDevice(0, 1, dev_dir=spidev.dev_dir)
    spi.close()
    spi.close()
    with pytest.raises(SpiError, match="closed"):
        spi.transfer(b"\x00", speed_hz=500_000)


def test_a_failed_ioctl_is_an_spi_error_naming_the_device(spidev, monkeypatch):
    def broken(fd, request, arg, mutate_flag=True):
        if request == SPI_IOC_MESSAGE_1:
            raise OSError(5, "Input/output error")
        return spidev.ioctl(fd, request, arg, mutate_flag)

    with linux_spi.LinuxSpiDevice(0, 1, dev_dir=spidev.dev_dir) as spi:
        monkeypatch.setattr(fcntl, "ioctl", broken)
        with pytest.raises(SpiError, match=r"spidev0\.1.*Input/output error"):
            spi.transfer(b"\x00", speed_hz=500_000)
