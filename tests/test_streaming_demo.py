"""Behavioral checks for association and preflight validation; no model download."""
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from streaming.demo import IoUTracker, build_arg_parser
from streaming.metrics import MetricsCollector
from streaming.pipeline import LatestFrameReader
from streaming.rtsp_publisher import build_ffmpeg_command


def detection(class_id=1, score=0.9):
    return dict(box=[10, 10, 30, 30], score=score, class_id=class_id)


class TrackerTests(unittest.TestCase):
    def test_same_object_retains_identity_but_different_class_does_not(self):
        tracker = IoUTracker()
        first = [detection()]
        tracker.update(first, 0)
        second = [detection(), detection(class_id=2)]
        tracker.update(second, 1)
        self.assertEqual(first[0]['track_id'], second[0]['track_id'])
        self.assertNotEqual(second[0]['track_id'], second[1]['track_id'])

    def test_one_track_cannot_be_assigned_twice(self):
        tracker = IoUTracker()
        first = [detection()]
        tracker.update(first, 0)
        second = [detection(score=0.5), detection(score=0.95)]
        tracker.update(second, 1)
        self.assertEqual(second[1]['track_id'], first[0]['track_id'])
        self.assertNotEqual(second[0]['track_id'], second[1]['track_id'])

    def test_track_expires_after_gap(self):
        tracker = IoUTracker()
        first = [detection()]
        tracker.update(first, 0)
        second = [detection()]
        tracker.update(second, 11)
        self.assertNotEqual(first[0]['track_id'], second[0]['track_id'])

    def test_disjoint_and_degenerate_boxes_have_zero_iou(self):
        self.assertEqual(IoUTracker.iou([0, 0, 1, 1], [2, 2, 3, 3]), 0)
        self.assertEqual(IoUTracker.iou([0, 0, 0, 0], [0, 0, 0, 0]), 0)


class PreflightTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, '-m', 'streaming.demo', *args],
                              capture_output=True, text=True, timeout=30)

    def test_help_does_not_load_model(self):
        result = self.run_cli('--help')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_cli('--model', 'yolo', '--weights', str(Path(tmp)/'absent.pt'),
                                  '--output-dir', str(Path(tmp)/'out'))
            self.assertEqual(result.returncode, 2)
            self.assertIn('Checkpoint does not exist', result.stderr)
            self.assertFalse((Path(tmp)/'out').exists())

    def test_invalid_warmup_and_nonempty_output_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp)/'local.pt'
            weights.touch()
            base = ['--model', 'yolo', '--weights', str(weights), '--output-dir', tmp]
            invalid = self.run_cli(*base, '--warmup', '3', '--max-frames', '3')
            self.assertEqual(invalid.returncode, 2)
            self.assertIn('warmup < max-frames', invalid.stderr)
            occupied = self.run_cli(*base)
            self.assertEqual(occupied.returncode, 2)
            self.assertIn('preserve earlier evidence', occupied.stderr)

    def test_latest_frame_flag_defaults_false_and_can_be_enabled(self):
        parser = build_arg_parser()
        default_args = parser.parse_args(['--model', 'yolo', '--weights', 'w.pt'])
        self.assertFalse(default_args.latest_frame)
        self.assertIsNone(default_args.output_dir)
        enabled_args = parser.parse_args(['--model', 'yolo', '--weights', 'w.pt', '--output-dir', 'out', '--latest-frame'])
        self.assertTrue(enabled_args.latest_frame)

    def test_save_video_without_output_dir_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp)/'local.pt'
            weights.touch()
            res = self.run_cli('--model', 'yolo', '--weights', str(weights), '--save-video')
            self.assertEqual(res.returncode, 2)
            self.assertIn('--save-video requires --output-dir', res.stderr)


class MetricsCollectorTests(unittest.TestCase):
    def test_none_output_dir_skips_file_creation_but_computes_summary(self):
        collector = MetricsCollector(None, warmup_frames=1)
        collector.start()
        collector.record_frame(0, 1.0, 10.0, 12.0, [])
        collector.record_frame(1, 1.0, 20.0, 25.0, [])
        summary = collector.finalize({}, 'completed')
        self.assertEqual(summary['frames'], 2)
        self.assertEqual(summary['measured_frames'], 1)
        self.assertAlmostEqual(summary['infer_fps'], 50.0)


class FakeCapture:
    def __init__(self, frames):
        self._frames = list(frames)
        self._idx = 0

    def read(self):
        if self._idx < len(self._frames):
            val = self._frames[self._idx]
            self._idx += 1
            time.sleep(0.005)
            return True, val
        return False, None


class LatestFrameReaderTests(unittest.TestCase):
    def test_drops_stale_frames_and_returns_newest(self):
        cap = FakeCapture([1, 2, 3, 4, 5])
        reader = LatestFrameReader(cap)
        reader.start()
        try:
            time.sleep(0.06)
            ok, frame = reader.read(timeout_s=1.0)
            self.assertTrue(ok)
            self.assertEqual(frame, 5)
            self.assertEqual(reader.dropped_frames, 4)
        finally:
            reader.stop()


class RtspPublisherTests(unittest.TestCase):
    def test_build_ffmpeg_command_uses_stream_copy_over_tcp(self):
        cmd = build_ffmpeg_command(Path('video.mp4'), 'rtsp://127.0.0.1:8554/live/traffic')
        self.assertEqual(
            cmd,
            [
                'ffmpeg', '-re', '-stream_loop', '-1',
                '-i', 'video.mp4',
                '-map', '0:v:0', '-an', '-c:v', 'copy',
                '-f', 'rtsp', '-rtsp_transport', 'tcp',
                'rtsp://127.0.0.1:8554/live/traffic',
            ],
        )


if __name__ == '__main__':
    unittest.main()
