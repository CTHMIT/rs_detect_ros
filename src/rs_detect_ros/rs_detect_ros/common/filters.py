#!/usr/bin/env python3
"""
Filtering and Tracking Utilities

Implements One Euro Filter for smoothing and Hampel filter for outlier detection.
"""

import math
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import DefaultDict, Deque, Dict, List, Optional, Set, Tuple

import numpy as np
import numpy.typing as npt


@dataclass
class Detection:
    """Represents a single object detection."""

    x: float
    y: float
    theta: float | None
    timestamp: float

    def position(self) -> tuple[float, float]:
        """Get (x, y) position tuple."""
        return (self.x, self.y)


@dataclass
class TrackState:
    """Represents the state of a tracked object."""

    x: float
    y: float
    theta: float | None
    timestamp: float
    track_id: int
    class_id: int

    def to_tuple(self) -> tuple[int, int, float, float, float | None]:
        """Convert to output tuple format."""
        return (self.class_id, self.track_id, self.x, self.y, self.theta)


@dataclass
class TrackerStatistics:
    """Statistics for the multi-object tracker."""

    total_tracks: int
    tracks_by_class: dict[int, int]
    total_created: int
    total_deleted: int
    class_statistics: dict[str, float] = field(default_factory=dict)


class Filter(ABC):
    """Abstract base class for all filters."""

    @abstractmethod
    def reset(self) -> None:
        """Reset filter state."""
        pass


class OneEuroFilter(Filter):
    """
    One Euro Filter for low-latency signal smoothing.

    Adapts filtering strength based on signal velocity, providing smooth results
    with minimal lag.

    References:
        Casiez, G., Roussel, N., & Vogel, D. (2012). 1€ filter: A simple speed-based
        low-pass filter for noisy input in interactive systems.
    """

    def __init__(
        self, fps: float, min_cutoff: float = 1.7, beta: float = 0.3, d_cutoff: float = 1.0
    ) -> None:
        """
        Initialize One Euro Filter.

        Args:
            fps: Signal frequency in Hz
            min_cutoff: Minimum cutoff frequency (lower = more smoothing)
            beta: Cutoff slope (higher = more responsive to velocity)
            d_cutoff: Cutoff frequency for derivative
        """
        self.te: float = 1.0 / max(fps, 1e-6)  # Time step
        self.min_cutoff: float = min_cutoff
        self.beta: float = beta
        self.d_cutoff: float = d_cutoff

        self.x_prev: float | None = None
        self.dx_prev: float = 0.0

    def _smoothing_factor(self, cutoff: float) -> float:
        """
        Calculate smoothing factor (alpha) from cutoff frequency.

        Args:
            cutoff: Cutoff frequency

        Returns:
            Smoothing factor alpha
        """
        tau: float = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / self.te)

    def __call__(self, x: float) -> float:
        """
        Filter a new measurement.

        Args:
            x: New measurement value

        Returns:
            Filtered value
        """
        if self.x_prev is None:
            self.x_prev = float(x)
            return self.x_prev

        # Calculate velocity
        dx: float = (x - self.x_prev) / self.te

        # Filter velocity
        alpha_d: float = self._smoothing_factor(self.d_cutoff)
        self.dx_prev = alpha_d * dx + (1.0 - alpha_d) * self.dx_prev

        # Adaptive cutoff based on velocity
        cutoff: float = self.min_cutoff + self.beta * abs(self.dx_prev)

        # Filter position
        alpha: float = self._smoothing_factor(cutoff)
        x_filtered: float = alpha * x + (1.0 - alpha) * self.x_prev

        self.x_prev = x_filtered
        return x_filtered

    def reset(self) -> None:
        """Reset filter state."""
        self.x_prev = None
        self.dx_prev = 0.0


class HampelFilter2D(Filter):
    """
    2D Hampel Filter for outlier detection and removal.

    Uses median absolute deviation (MAD) to identify and replace outliers
    with the median value.
    """

    def __init__(self, window_size: int = 9, threshold: float = 3.5) -> None:
        """
        Initialize Hampel Filter.

        Args:
            window_size: Size of the sliding window (will be made odd)
            threshold: Number of MADs away from median to consider outlier
        """
        self.window_size: int = window_size if window_size % 2 == 1 else window_size + 1
        self.threshold: float = threshold
        self.buf_x: Deque[float] = deque(maxlen=self.window_size)
        self.buf_y: Deque[float] = deque(maxlen=self.window_size)
        self.buf_theta: Deque[float] = deque(maxlen=self.window_size)
        self.buf_time: Deque[float] = deque(maxlen=self.window_size)
        self.mad_to_std: float = 1.4826  # Conversion factor to standard deviation

    def _detect_outlier(self, buffer: Deque[float], value: float) -> float:
        """
        Detect if value is an outlier and return filtered value.

        Args:
            buffer: Historical values
            value: Current value to check

        Returns:
            Median if outlier detected, otherwise original value
        """
        if len(buffer) == 0:
            return float(value)

        arr: npt.NDArray[np.floating] = np.array(buffer)
        median: float = float(np.median(arr))

        mad: float = self.mad_to_std * float(np.median(np.abs(arr - median)))
        threshold_value: float = self.threshold * max(mad, 1.0)

        if abs(value - median) > threshold_value:
            return median

        return float(value)

    def process(
        self, x: float, y: float, theta: float | None = None, timestamp: float | None = None
    ) -> tuple[float, float, float | None]:
        """
        Process new 2D point (and optionally angle).

        Args:
            x: X coordinate
            y: Y coordinate
            theta: Optional angle in degrees
            timestamp: Optional timestamp

        Returns:
            Tuple of (filtered_x, filtered_y, filtered_theta)
        """
        self.buf_x.append(x)
        self.buf_y.append(y)

        if theta is not None:
            self.buf_theta.append(theta)
        if timestamp is not None:
            self.buf_time.append(timestamp)

        x_filtered: float = self._detect_outlier(self.buf_x, x)
        y_filtered: float = self._detect_outlier(self.buf_y, y)

        theta_filtered: float | None = None
        if theta is not None and len(self.buf_theta) > 0:
            theta_filtered = self._detect_outlier(self.buf_theta, theta)

        return x_filtered, y_filtered, theta_filtered

    def reset(self) -> None:
        """Clear all buffers."""
        self.buf_x.clear()
        self.buf_y.clear()
        self.buf_theta.clear()
        self.buf_time.clear()


class Track:
    """
    Single object track with temporal filtering.

    Combines Hampel outlier detection with One Euro smoothing for
    robust position and angle tracking.
    """

    def __init__(
        self,
        fps: float,
        window_size: int = 9,
        hampel_threshold: float = 3.5,
        min_cutoff: float = 1.7,
        beta: float = 0.3,
    ) -> None:
        """
        Initialize track.

        Args:
            fps: Frame rate for filter configuration
            window_size: Hampel filter window size
            hampel_threshold: Hampel outlier threshold
            min_cutoff: One Euro minimum cutoff frequency
            beta: One Euro beta parameter
        """
        self.hampel: HampelFilter2D = HampelFilter2D(window_size, hampel_threshold)

        # One Euro filters for x, y, theta
        self.filter_x: OneEuroFilter = OneEuroFilter(fps, min_cutoff, beta)
        self.filter_y: OneEuroFilter = OneEuroFilter(fps, min_cutoff, beta)
        self.filter_theta: OneEuroFilter = OneEuroFilter(fps, min_cutoff, beta)

        # Track state
        self.last_update: tuple[float, float, float | None, float] | None = None
        self.missed_frames: int = 0
        self.total_updates: int = 0

    def update(
        self, x: float, y: float, theta: float | None, timestamp: float
    ) -> tuple[float, float, float | None, float]:
        """
        Update track with new detection.

        Args:
            x: X position
            y: Y position
            theta: Angle in degrees (or None)
            timestamp: Update timestamp

        Returns:
            Tuple of (filtered_x, filtered_y, filtered_theta, timestamp)
        """
        # Apply Hampel filter
        x_hampel, y_hampel, theta_hampel = self.hampel.process(x, y, theta, timestamp)

        # Apply One Euro filter
        x_smooth: float = self.filter_x(x_hampel)
        y_smooth: float = self.filter_y(y_hampel)

        theta_smooth: float | None = None
        if theta_hampel is not None:
            theta_smooth = self.filter_theta(theta_hampel)

        self.last_update = (x_smooth, y_smooth, theta_smooth, timestamp)
        self.missed_frames = 0
        self.total_updates += 1

        return self.last_update

    def get_state(self) -> tuple[float, float, float | None, float] | None:
        """
        Get current track state.

        Returns:
            Current state tuple or None if never updated
        """
        return self.last_update

    def age(self) -> None:
        """Increment missed frame counter."""
        self.missed_frames += 1

    def is_alive(self, max_missed: int) -> bool:
        """
        Check if track should be kept alive.

        Args:
            max_missed: Maximum allowed missed frames

        Returns:
            True if track should be kept, False otherwise
        """
        return self.missed_frames <= max_missed

    def reset(self) -> None:
        """Reset all filters."""
        self.hampel.reset()
        self.filter_x.reset()
        self.filter_y.reset()
        self.filter_theta.reset()
        self.last_update = None
        self.missed_frames = 0
        self.total_updates = 0


class MultiObjectTracker:
    """
    Multi-object tracker with temporal filtering.

    Manages multiple tracked objects across frames with data association,
    filtering, and track lifecycle management.
    """

    def __init__(
        self,
        fps: float,
        window_size: int = 9,
        hampel_threshold: float = 3.5,
        max_distance: float = 30.0,
        max_missed_frames: int = 15,
        min_cutoff: float = 1.7,
        beta: float = 0.3,
    ) -> None:
        """
        Initialize multi-object tracker.

        Args:
            fps: Frame rate for filter configuration
            window_size: Hampel filter window size
            hampel_threshold: Hampel outlier threshold
            max_distance: Maximum distance for detection-track association (pixels)
            max_missed_frames: Maximum frames a track can be missed before deletion
            min_cutoff: One Euro minimum cutoff frequency
            beta: One Euro beta parameter
        """
        self.fps: float = fps
        self.window_size: int = window_size
        self.hampel_threshold: float = hampel_threshold
        self.max_distance: float = max_distance
        self.max_missed_frames: int = max_missed_frames
        self.min_cutoff: float = min_cutoff
        self.beta: float = beta

        self.tracks: DefaultDict[int, dict[int, Track]] = defaultdict(dict)
        self.next_track_id: DefaultDict[int, int] = defaultdict(int)
        self.total_tracks_created: int = 0
        self.total_tracks_deleted: int = 0

    @staticmethod
    def _compute_distance(pos1: tuple[float, float], pos2: tuple[float, float]) -> float:
        """
        Compute Euclidean distance between two 2D positions.

        Args:
            pos1: First position (x, y)
            pos2: Second position (x, y)

        Returns:
            Euclidean distance
        """
        return math.hypot(pos1[0] - pos2[0], pos1[1] - pos2[1])

    def _associate_detections(
        self, class_id: int, detections: list[tuple[float, float, float | None, float]]
    ) -> dict[int, int]:
        """
        Associate detections with existing tracks using greedy nearest neighbor.

        Args:
            class_id: Object class ID
            detections: List of (x, y, theta, timestamp) tuples

        Returns:
            Dictionary mapping detection index to track ID
        """
        tracks: dict[int, Track] = self.tracks[class_id]

        if not detections:
            return {}

        assignments: dict[int, int] = {}
        used_detections: set[int] = set()

        # Get active tracks with valid state
        active_tracks: list[tuple[int, Track]] = [
            (tid, trk) for tid, trk in tracks.items() if trk.last_update is not None
        ]

        # Greedy association: for each track, find closest detection
        for track_id, track in active_tracks:
            assert track.last_update is not None  # For mypy
            track_pos: tuple[float, float] = (track.last_update[0], track.last_update[1])

            # Find all valid candidates
            candidates: list[tuple[int, float]] = [
                (det_idx, self._compute_distance(track_pos, (det[0], det[1])))
                for det_idx, det in enumerate(detections)
                if det_idx not in used_detections
            ]

            if not candidates:
                continue

            # Find best match
            best_idx, best_dist = min(candidates, key=lambda x: x[1])

            if best_dist <= self.max_distance:
                assignments[best_idx] = track_id
                used_detections.add(best_idx)

        # Create new tracks for unassigned detections
        for det_idx in range(len(detections)):
            if det_idx not in used_detections:
                new_track_id: int = self.next_track_id[class_id]
                self.next_track_id[class_id] += 1

                tracks[new_track_id] = Track(
                    self.fps, self.window_size, self.hampel_threshold, self.min_cutoff, self.beta
                )

                assignments[det_idx] = new_track_id
                self.total_tracks_created += 1

        return assignments

    def update(
        self, detections_by_class: dict[int, list[tuple[float, float, float | None, float]]]
    ) -> list[tuple[int, int, float, float, float | None]]:
        """
        Update tracker with new detections.

        Args:
            detections_by_class: Dictionary mapping class_id to list of
                                (x, y, theta, timestamp) tuples

        Returns:
            List of (class_id, track_id, x, y, theta) tuples for all active tracks
        """
        output_tracks: list[tuple[int, int, float, float, float | None]] = []

        for class_id, detections in detections_by_class.items():
            tracks: dict[int, Track] = self.tracks[class_id]

            if len(detections) == 0:
                # Age all tracks if no detections
                for track in tracks.values():
                    track.age()
            else:
                # Associate detections with tracks
                assignments: dict[int, int] = self._associate_detections(class_id, detections)

                # Update matched tracks
                updated_tracks: set[int] = set()
                for det_idx, (x, y, theta, timestamp) in enumerate(detections):
                    track_id: int | None = assignments.get(det_idx)
                    if track_id is not None:
                        x_f, y_f, theta_f, _ = tracks[track_id].update(x, y, theta, timestamp)
                        output_tracks.append((class_id, track_id, x_f, y_f, theta_f))
                        updated_tracks.add(track_id)

                # Age unmatched tracks
                for track_id, track in tracks.items():
                    if track_id not in updated_tracks:
                        track.age()

            # Remove dead tracks
            dead_tracks: list[int] = [
                tid
                for tid, track in list(tracks.items())
                if not track.is_alive(self.max_missed_frames)
            ]

            for tid in dead_tracks:
                del tracks[tid]
                self.total_tracks_deleted += 1

        return output_tracks

    def update_with_detections(
        self, detections_by_class: dict[int, list[Detection]]
    ) -> list[TrackState]:
        """
        Update tracker with Detection objects.

        Args:
            detections_by_class: Dictionary mapping class_id to list of Detection objects

        Returns:
            List of TrackState objects for all active tracks
        """
        # Convert Detection objects to tuples
        detections_tuples: dict[int, list[tuple[float, float, float | None, float]]] = {
            class_id: [(d.x, d.y, d.theta, d.timestamp) for d in dets]
            for class_id, dets in detections_by_class.items()
        }

        # Update using tuple format
        raw_tracks = self.update(detections_tuples)

        # Convert to TrackState objects
        return [
            TrackState(x=x, y=y, theta=theta, timestamp=0.0, track_id=tid, class_id=cid)
            for cid, tid, x, y, theta in raw_tracks
        ]

    def get_statistics(self) -> TrackerStatistics:
        """
        Get tracker statistics.

        Returns:
            TrackerStatistics object containing tracker metrics
        """
        tracks_by_class: dict[int, int] = {cls: len(tracks) for cls, tracks in self.tracks.items()}

        stats = TrackerStatistics(
            total_tracks=sum(len(tracks) for tracks in self.tracks.values()),
            tracks_by_class=tracks_by_class,
            total_created=self.total_tracks_created,
            total_deleted=self.total_tracks_deleted,
        )

        # Add per-class statistics
        for class_id, tracks in self.tracks.items():
            if tracks:
                missed_counts: list[int] = [t.missed_frames for t in tracks.values()]
                stats.class_statistics[f"class_{class_id}_max_missed"] = (
                    float(max(missed_counts)) if missed_counts else 0.0
                )
                stats.class_statistics[f"class_{class_id}_avg_missed"] = (
                    sum(missed_counts) / len(missed_counts) if missed_counts else 0.0
                )

        return stats

    def reset(self) -> None:
        """Reset all tracks and statistics."""
        self.tracks.clear()
        self.next_track_id.clear()
        self.total_tracks_created = 0
        self.total_tracks_deleted = 0
