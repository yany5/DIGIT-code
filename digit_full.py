#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
整合版 DIGIT 接口（Digit + DigitHandler）
你只需要：
    python digit_full.py
就能尝试连接（包括 DIGIT 或普通 /dev/video* 摄像头）并保存图像。
"""

import logging
import typing

import cv2
import numpy as np
import pyudev

logger = logging.getLogger(__name__)

# ---------------------------------------------------------
#                DigitHandler（设备发现）
# ---------------------------------------------------------


class DigitHandler:
    @staticmethod
    def _parse(digit_dev: typing.Dict[str, str]) -> typing.Dict[str, str]:
        """从 udev 设备解析信息（真 DIGIT 时用）"""
        return {
            "dev_name": digit_dev["DEVNAME"],
            "manufacturer": digit_dev.get("ID_VENDOR", "Unknown"),
            "model": digit_dev.get("ID_MODEL", "Unknown"),
            "revision": digit_dev.get("ID_REVISION", "0"),
            # 如果没有序列号，就用 DEVNAME 代替
            "serial": digit_dev.get("ID_SERIAL_SHORT", digit_dev["DEVNAME"]),
        }

    @staticmethod
    def list_digits() -> typing.List[typing.Dict[str, str]]:
        """
        列出所有可用的视频设备：
        1. 先尝试打开 /dev/video0, /dev/video1 ... 作为“通用摄像头”（包括你现在这个能用的）
        2. 如果上面一个都没有，再用 udev 搜索真正 ID_MODEL="DIGIT" 的设备
        """
        candidate_devices = [f"/dev/video{i}" for i in range(4)]  # 你可以改大一点范围
        found_devices: typing.List[typing.Dict[str, str]] = []

        for dev in candidate_devices:
            cap = None
            try:
                cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
                if cap is not None and cap.isOpened():
                    found_devices.append(
                        {
                            "dev_name": dev,
                            "manufacturer": "Unknown",
                            "model": "Unknown",
                            "revision": "0",
                            # 把设备路径当成“伪序列号”
                            "serial": dev,
                        }
                    )
            except Exception:
                # 打不开就忽略这个节点
                pass
            finally:
                if cap is not None:
                    cap.release()

        # 如果找到了至少一个可用 /dev/video*，就直接返回
        if found_devices:
            return found_devices

        # 否则，退回到 udev，查真正的 DIGIT（ID_MODEL="DIGIT"）
        context = pyudev.Context()
        devices = context.list_devices(subsystem="video4linux", ID_MODEL="DIGIT")
        digits = [DigitHandler._parse(dev) for dev in devices]
        return digits

    @staticmethod
    def find_digit(serial: str) -> typing.Optional[typing.Dict[str, str]]:
        """根据“序列号”查找设备（对于普通摄像头，serial 就是 /dev/videoX）"""
        digits = DigitHandler.list_digits()
        for d in digits:
            if d["serial"] == serial:
                return d
        return None


# ---------------------------------------------------------
#                     Digit（核心控制）
# ---------------------------------------------------------


class DigitDefaults:
    STREAMS = {
        "VGA": {
            "resolution": {"width": 640, "height": 480},
            "fps": {"30fps": 30, "15fps": 15},
        },
        "QVGA": {
            "resolution": {"width": 320, "height": 240},
            "fps": {"60fps": 60, "30fps": 30},
        },
    }
    LIGHTING_MIN = 0
    LIGHTING_MAX = 15


class Digit(DigitDefaults):
    __LIGHTING_SCALER = 17

    def __init__(self, serial: str = None, name: str = None):
        self.serial = serial
        self.name = name

        self.__dev: typing.Optional[cv2.VideoCapture] = None
        self.dev_name = ""
        self.manufacturer = ""
        self.model = ""
        self.revision = 0

        self.resolution: typing.Dict[str, int] = {}
        self.fps: int = 0
        self.intensity: int = 0

        if serial is not None:
            self.populate(serial)

    # ------------------------- 基础连接 -------------------------

    def populate(self, serial: str):
        """根据序列号从系统中读取设备信息"""
        info = DigitHandler.find_digit(serial)
        if info is None:
            raise Exception(f"找不到序列号为 {serial} 的设备")
        self.dev_name = info["dev_name"]
        self.manufacturer = info["manufacturer"]
        self.model = info["model"]
        self.revision = int(info["revision"])
        self.serial = info["serial"]

    def connect(self):
        """连接设备并设置默认流参数"""
        logger.info(f"{self.serial}: Connecting to device {self.dev_name}")
        self.__dev = cv2.VideoCapture(self.dev_name, cv2.CAP_V4L2)
        if not self.__dev.isOpened():
            raise Exception(f"无法打开视频流 {self.dev_name}")

        logger.info(f"{self.serial}: Setting defaults to QVGA, 60fps.")
        # 默认设置：QVGA + 60fps
        self.set_resolution(self.STREAMS["QVGA"])
        self.set_fps(self.STREAMS["QVGA"]["fps"]["60fps"])

        # 如果是“真正的” DIGIT（假设 revision >= 200），才去调灯光
        if self.revision >= 200:
            logger.info(f"{self.serial}: Setting LED intensity to max.")
            self.set_intensity(self.LIGHTING_MAX)
        else:
            logger.debug(
                f"{self.serial}: 非 DIGIT 或旧固件（revision={self.revision}），跳过 LED 配置。"
            )

    def disconnect(self):
        if self.__dev:
            self.__dev.release()
            self.__dev = None

    # ------------------------- 参数设置 -------------------------

    def set_resolution(self, res: dict):
        self.resolution = res["resolution"]
        w = self.resolution["width"]
        h = self.resolution["height"]
        self.__dev.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.__dev.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

    def set_fps(self, fps: int):
        self.fps = fps
        self.__dev.set(cv2.CAP_PROP_FPS, fps)

    def set_intensity(self, intensity: int):
        """设置整体亮度 0–15"""
        if self.revision < 200:
            intensity = int(intensity / self.__LIGHTING_SCALER)
            logger.warning(
                "旧固件 / 非 DIGIT 设备，不支持独立 RGB 控制，缩放整体亮度值。"
            )
        return self.set_intensity_rgb(intensity, intensity, intensity)

    def set_intensity_rgb(self, r: int, g: int, b: int):
        """设置 RGB 独立亮度（0–15）"""
        if not all(x in range(self.LIGHTING_MIN, self.LIGHTING_MAX + 1) for x in [r, g, b]):
            raise ValueError("亮度必须在 0–15 之间")
        code = (r << 8) | (g << 4) | b
        self.intensity = code
        # 利用 ZOOM 控制字传给固件（对于普通摄像头可能没效果）
        self.__dev.set(cv2.CAP_PROP_ZOOM, code)
        return code

    # ------------------------- 图像功能 -------------------------

    def get_frame(self, transpose: bool = False) -> np.ndarray:
        if self.__dev is None:
            raise Exception("设备尚未连接，请先调用 connect()")
        ret, frame = self.__dev.read()
        if not ret or frame is None:
            raise Exception("无法读取图像帧")
        # 默认做 DIGIT 所需的 transpose + flip 修正
        if not transpose:
            frame = cv2.transpose(frame)
            frame = cv2.flip(frame, 0)
        return frame

    def save_frame(self, path: str) -> np.ndarray:
        frame = self.get_frame()
        cv2.imwrite(path, frame)
        return frame

    def show_view(self):
        """实时显示图像（ESC 退出）"""
        if self.__dev is None:
            raise Exception("设备尚未连接，请先调用 connect()")
        window_name = f"DIGIT View {self.serial}"
        while True:
            frame = self.get_frame()
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) == 27:  # ESC 退出
                break
        cv2.destroyAllWindows()

    def info(self) -> str:
        has_dev = self.__dev is not None
        is_connected = self.__dev.isOpened() if has_dev else False
        info = (
            f"Name: {self.name if self.name else ''} {self.dev_name}"
            f"\n\t- Model: {self.model}"
            f"\n\t- Revision: {self.revision}"
            f"\n\t- Connected?: {is_connected}"
        )
        if is_connected:
            info += (
                f"\nStream Info:"
                f"\n\t- Resolution: {self.resolution.get('width', 'N/A')} x {self.resolution.get('height', 'N/A')}"
                f"\n\t- FPS: {self.fps}"
                f"\n\t- LED Intensity (encoded): {self.intensity}"
            )
        return info


# ---------------------------------------------------------
#            示例程序（你可以直接运行）
# ---------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("正在扫描可用的视频设备（包括 DIGIT 和普通摄像头）...")
    devices = DigitHandler.list_digits()

    if not devices:
        print("❌ 没找到任何可用的视频设备，请检查 USB 连接或驱动。")
        raise SystemExit(1)

    print("\n找到的设备:")
    for dev in devices:
        print(
            f"- 序列号: {dev['serial']}, 设备路径: {dev['dev_name']}, 型号: {dev['model']}"
        )

    # 默认使用第一个
    serial = devices[0]["serial"]
    print(f"\n默认使用第一个设备 (序列号/标识: {serial})\n")

    digit = Digit(serial=serial, name="DIGIT")

    digit.connect()
    try:
        print("设备信息:\n" + digit.info())
        print("\n丢弃前 10 帧以确保图像稳定...")
        for _ in range(10):
            _ = digit.get_frame()

        print("\n采集并保存一帧图像 (digit_image.png)...")
        frame = digit.save_frame("digit_image.png")
        print(f"采集完成，图像尺寸: {frame.shape}")
    except Exception as e:
        print(f"操作过程中出现错误: {e}")
    finally:
        digit.disconnect()
        print("\n已断开设备连接。")
