import io
import time
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from PIL import Image
from openpi_client import image_tools
from turtle2_controller.Turtle2Controller import robot_controller_access


IMAGE_SIZE = 224


def decode_jpeg_image(image_bytes: bytes) -> np.ndarray:
    """Decode JPEG bytes from the xrobot SDK into an RGB uint8 image."""
    with Image.open(io.BytesIO(image_bytes)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Match the image preprocessing expected by the xrobot policy."""
    resized = image_tools.resize_with_pad(image, IMAGE_SIZE, IMAGE_SIZE)
    return image_tools.convert_to_uint8(resized)


def build_observation(
    head_image: np.ndarray,
    left_wrist_image: np.ndarray,
    right_wrist_image: np.ndarray,
    state: np.ndarray,
    prompt: str,
) -> dict:
    return {
        "images": {
            "cam_high": preprocess_image(head_image),
            "cam_left_wrist": preprocess_image(left_wrist_image),
            "cam_right_wrist": preprocess_image(right_wrist_image),
        },
        "state": np.asarray(state, dtype=np.float32),
        "prompt": prompt,
    }


def split_action(action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (14,):
        raise ValueError(f"Expected a 14-dim action, got shape {action.shape}")
    return action[:7], action[7:]


def build_state(left_arm: list[float], right_arm: list[float]) -> np.ndarray:
    return np.asarray([*left_arm, *right_arm], dtype=np.float32)


@dataclass
class XRobot:
    prompt: str

    def __post_init__(self) -> None:
        self._robot = robot_controller_access(True)
        # Give camera subscribers a moment to receive their first frames.
        time.sleep(2.0)

    def get_observation(self) -> dict:
        left_arm, right_arm = self._robot.arms_data()
        state = build_state(left_arm, right_arm)

        left_wrist_image = decode_jpeg_image(self._robot.cam1_compress())
        head_image = decode_jpeg_image(self._robot.cam2_compress())
        right_wrist_image = decode_jpeg_image(self._robot.cam3_compress())

        return build_observation(
            head_image=head_image,
            left_wrist_image=left_wrist_image,
            right_wrist_image=right_wrist_image,
            state=state,
            prompt=self.prompt,
        )

    def get_state(self) -> np.ndarray:
        left_arm, right_arm = self._robot.arms_data()
        return build_state(left_arm, right_arm)

    def execute_action(self, action: np.ndarray) -> None:
        left_action, right_action = split_action(action)
        self._robot.arms_control(left_action.tolist(), right_action.tolist())
