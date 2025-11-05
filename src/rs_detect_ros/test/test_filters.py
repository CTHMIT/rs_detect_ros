#!/usr/bin/env python3
"""Unit tests for filters module."""

import numpy as np
import pytest

from rs_detect_ros.common.filters import (
    Detection,
    HampelFilter2D,
    MultiObjectTracker,
    OneEuroFilter,
    Track,
    TrackerStatistics,
    TrackState,
)


class TestOneEuroFilter:
    """Test One Euro Filter."""

    def test_initialization(self):
        filter = OneEuroFilter(fps=30, min_cutoff=1.0, beta=0.3)
        assert filter.te == pytest.approx(1.0 / 30)
        assert filter.min_cutoff == 1.0
        assert filter.beta == 0.3

    def test_first_value(self):
        filter = OneEuroFilter(fps=30)
        result = filter(10.0)
        assert result == 10.0

    def test_smoothing(self):
        filter = OneEuroFilter(fps=30, min_cutoff=1.0, beta=0.1)
        values = [10.0, 10.5, 11.0, 10.8, 10.9]
        results = [filter(v) for v in values]

        # Output should be smoother than input
        input_variance = np.var(values)
        output_variance = np.var(results)
        assert output_variance < input_variance

    def test_reset(self):
        filter = OneEuroFilter(fps=30)
        filter(10.0)
        filter.reset()
        assert filter.x_prev is None
        assert filter.dx_prev == 0.0


class TestHampelFilter2D:
    """Test Hampel Filter."""

    def test_initialization(self):
        filter = HampelFilter2D(window_size=9, threshold=3.5)
        assert filter.window_size == 9
        assert filter.threshold == 3.5

    def test_outlier_detection(self):
        filter = HampelFilter2D(window_size=5, threshold=3.0)

        # Normal values
        for i in range(10):
            x, y, _ = filter.process(100.0, 100.0)

        # Outlier
        x_out, y_out, _ = filter.process(200.0, 200.0)

        # Should return median, not outlier
        assert x_out < 150.0
        assert y_out < 150.0

    def test_angle_processing(self):
        filter = HampelFilter2D(window_size=5)
        x, y, theta = filter.process(10.0, 20.0, 45.0)
        assert theta == 45.0


class TestTrack:
    """Test single object Track."""

    def test_initialization(self):
        track = Track(fps=30, window_size=5)
        assert track.missed_frames == 0
        assert track.total_updates == 0

    def test_update(self):
        track = Track(fps=30)
        x, y, theta, ts = track.update(100.0, 200.0, None, 1.0)

        assert track.total_updates == 1
        assert track.missed_frames == 0
        assert x == pytest.approx(100.0)
        assert y == pytest.approx(200.0)

    def test_age(self):
        track = Track(fps=30)
        track.update(100.0, 200.0, None, 1.0)
        track.age()
        assert track.missed_frames == 1

    def test_is_alive(self):
        track = Track(fps=30)
        track.update(100.0, 200.0, None, 1.0)
        assert track.is_alive(max_missed=5)

        for _ in range(6):
            track.age()
        assert not track.is_alive(max_missed=5)


class TestMultiObjectTracker:
    """Test multi-object tracker."""

    def test_initialization(self):
        tracker = MultiObjectTracker(fps=30)
        assert tracker.fps == 30
        assert tracker.total_tracks_created == 0

    def test_single_detection(self):
        tracker = MultiObjectTracker(fps=30)
        detections = {0: [(100.0, 200.0, None, 1.0)]}
        tracks = tracker.update(detections)

        assert len(tracks) == 1
        assert tracker.total_tracks_created == 1

        class_id, track_id, x, y, theta = tracks[0]
        assert class_id == 0
        assert track_id == 0

    def test_multiple_frames(self):
        tracker = MultiObjectTracker(fps=30, max_distance=50)

        # Frame 1
        detections1 = {0: [(100.0, 200.0, None, 1.0)]}
        tracks1 = tracker.update(detections1)
        assert len(tracks1) == 1

        # Frame 2 - same object, slightly moved
        detections2 = {0: [(105.0, 205.0, None, 2.0)]}
        tracks2 = tracker.update(detections2)
        assert len(tracks2) == 1
        assert tracks2[0][1] == tracks1[0][1]  # Same track ID

    def test_track_deletion(self):
        tracker = MultiObjectTracker(fps=30, max_missed_frames=2)

        # Create track
        detections = {0: [(100.0, 200.0, None, 1.0)]}
        tracker.update(detections)

        # Miss 3 frames
        for _ in range(3):
            tracker.update({0: []})

        # Track should be deleted
        stats = tracker.get_statistics()
        assert stats.total_tracks == 0
        assert stats.total_deleted == 1

    def test_statistics(self):
        tracker = MultiObjectTracker(fps=30)
        detections = {0: [(100.0, 200.0, None, 1.0)], 1: [(300.0, 400.0, None, 1.0)]}
        tracker.update(detections)

        stats = tracker.get_statistics()
        assert stats.total_tracks == 2
        assert stats.total_created == 2
        assert len(stats.tracks_by_class) == 2


class TestDataClasses:
    """Test data classes."""

    def test_detection(self):
        det = Detection(x=10.0, y=20.0, theta=45.0, timestamp=1.0)
        assert det.position() == (10.0, 20.0)

    def test_track_state(self):
        state = TrackState(x=10.0, y=20.0, theta=45.0, timestamp=1.0, track_id=1, class_id=0)
        result = state.to_tuple()
        assert result == (0, 1, 10.0, 20.0, 45.0)

    def test_tracker_statistics(self):
        stats = TrackerStatistics(
            total_tracks=5, tracks_by_class={0: 3, 1: 2}, total_created=10, total_deleted=5
        )
        assert stats.total_tracks == 5
        assert stats.tracks_by_class[0] == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
