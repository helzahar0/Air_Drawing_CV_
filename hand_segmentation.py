import cv2
import numpy as np

YCRCB_LOWER = (0, 133, 77)
YCRCB_UPPER = (255, 180, 135)
HSV_SKIN_RANGES = (
    ((0, 20, 40), (25, 255, 255)),
    ((160, 20, 40), (180, 255, 255)),
)
BACKGROUND_DIFF_THRESHOLD = 25
BACKGROUND_UPDATE_RATE = 0.05
HAND_SAFE_MARGIN = 31
GAIN_LIMITS = (0.7, 1.4)
MAX_PROCESSING_WIDTH = 640
MIN_AREA_RATIO = 0.01
TRACKING_RANGE_RATIO = 0.2


class HandSegmenter:
    def __init__(self):
        self.set_background(None)

    def set_background(self, frame):
        self.previous_center = None
        if frame is None:
            self.background = None
            return
        _validate(frame)
        self.background = _prepare(frame).astype(np.float32)

    def get_hand_mask(self, frame):
        _validate(frame)
        blurred = _prepare(frame)
        mask = _skin_mask(blurred)
        difference = self._background_difference(blurred)
        if difference is not None:
            mask = cv2.bitwise_and(mask, cv2.inRange(difference, BACKGROUND_DIFF_THRESHOLD, 255))

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        hand = self._select_hand(mask)

        if difference is not None:
            self._update_background(blurred, difference, hand)

        if hand.shape != frame.shape[:2]:
            hand = cv2.resize(hand, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        return hand

    def _background_difference(self, blurred):
        if self.background is None or self.background.shape != blurred.shape:
            return None
        background = self.background.astype(np.uint8)
        background_level = np.median(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)[::4, ::4])
        frame_level = np.median(cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)[::4, ::4])
        gain = float(np.clip((background_level + 1) / (frame_level + 1), *GAIN_LIMITS))
        compensated = np.clip(blurred.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.absdiff(compensated, background), cv2.COLOR_BGR2GRAY)

    def _update_background(self, blurred, difference, hand):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (HAND_SAFE_MARGIN, HAND_SAFE_MARGIN))
        learn = (difference < BACKGROUND_DIFF_THRESHOLD) & (cv2.dilate(hand, kernel) == 0)
        self.background[learn] += BACKGROUND_UPDATE_RATE * (blurred[learn] - self.background[learn])

    def _select_hand(self, mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = MIN_AREA_RATIO * mask.size
        diagonal = float(np.hypot(*mask.shape))
        best, best_score, best_center = None, 0.0, None
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            solidity = area / max(cv2.contourArea(cv2.convexHull(contour)), 1.0)
            x, y, width, height = cv2.boundingRect(contour)
            center = np.array([x + width / 2, y + height / 2])
            score = area * (1.6 - solidity) ** 2
            if self.previous_center is not None:
                distance = np.linalg.norm(center - self.previous_center)
                score *= 1 + 3 * np.exp(-distance / (TRACKING_RANGE_RATIO * diagonal))
            if score > best_score:
                best, best_score, best_center = contour, score, center

        hand = np.zeros_like(mask)
        self.previous_center = best_center
        if best is not None:
            cv2.drawContours(hand, [best], -1, 255, cv2.FILLED)
        return hand


def _validate(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3):
        raise ValueError("frame must be a BGR uint8 image with shape (H, W, 3)")


def _prepare(frame):
    height, width = frame.shape[:2]
    if width > MAX_PROCESSING_WIDTH:
        size = (MAX_PROCESSING_WIDTH, max(1, round(height * MAX_PROCESSING_WIDTH / width)))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(frame, (5, 5), 0)


def _skin_mask(blurred):
    ycrcb = cv2.inRange(cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb), YCRCB_LOWER, YCRCB_UPPER)
    hsv_frame = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    hsv = np.zeros_like(ycrcb)
    for lower, upper in HSV_SKIN_RANGES:
        hsv = cv2.bitwise_or(hsv, cv2.inRange(hsv_frame, lower, upper))
    return cv2.bitwise_and(ycrcb, hsv)

