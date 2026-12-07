"""サーボで叩く部品のテスト。本物のサーボは使わず、動かした命令を記録する偽物に置き換える。

- 止めるときは、まだ叩いていない打を捨てて、最後に待つ角度（20° 上）に戻すこと
- PWM への書き込みに 1 回失敗しても、そのあとの打は続けること
- ssh が切れたとき・kill されたときも、Ctrl+C と同じ後始末を通ること

リポジトリの一番上で：python3 -m unittest discover tests
"""

import contextlib
import importlib.util
import io
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeTambourine:
    """HeightTambourine の代わり。動かした順に calls に残す。"""

    def __init__(self, servo=None, fail_first_hit=False, hit_sec=0.05):
        self.calls = []
        self.lock = threading.Lock()
        self.fail_first_hit = fail_first_hit
        self.hit_sec = hit_sec

    def prepare_lift(self, lift):
        with self.lock:
            self.calls.append(("prepare", lift))
        return 0.0

    def hit_lift(self, lift, past, hold):
        if self.fail_first_hit:
            self.fail_first_hit = False
            raise OSError("PWM に書き込めない（テスト）")
        time.sleep(self.hit_sec)  # 叩いている時間
        with self.lock:
            self.calls.append(("hit", lift))


class FakeServo:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeFollower:
    tempo_bpm = 75.0
    hit_beats = (8.0, 10.0, 12.0, 14.0)


class QuietTestCase(unittest.TestCase):
    """叩いたときの表示（「8拍目 … HIT」など）で、テストの結果が読みにくくならないように出さない。"""

    def setUp(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)


def wait_until(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


class HitterTest(QuietTestCase):
    """スマホから叩く（tap_remote.py の Hitter）。"""

    def make(self, tamb):
        import tap_remote

        servo = FakeServo()
        with mock.patch.object(tap_remote, "DryRunTambourine", lambda: tamb):
            hitter = tap_remote.Hitter(dry_run=True)
        hitter._servo = servo  # dry_run でも、止めるときに待つ角度へ戻すところを通す
        return hitter, servo

    def test_close_drops_pending_echo(self):
        import tap_remote

        tamb = FakeTambourine()
        hitter, servo = self.make(tamb)
        with mock.patch.object(tap_remote, "ECHO_INTERVAL_SEC", 0.3):
            hitter.request("こだま")  # 0.3 秒おきに何回も叩く予約
            self.assertTrue(wait_until(lambda: any(c[0] == "hit" for c in tamb.calls)))
            hitter.close()
        hits_at_close = sum(c[0] == "hit" for c in tamb.calls)
        time.sleep(0.8)  # 残りの予約が叩かれないこと
        self.assertEqual(sum(c[0] == "hit" for c in tamb.calls), hits_at_close)
        self.assertLess(hits_at_close, len(tap_remote.ECHO))
        self.assertEqual(tamb.calls[-1], ("prepare", 20))  # 最後は待つ角度
        self.assertTrue(servo.closed)
        self.assertFalse(hitter._thread.is_alive())

    def test_keeps_going_after_pwm_error(self):
        tamb = FakeTambourine(fail_first_hit=True)
        hitter, _ = self.make(tamb)
        hitter.request("強")  # これは失敗する
        hitter.request("強")
        self.assertTrue(wait_until(lambda: any(c[0] == "hit" for c in tamb.calls)))
        hitter.close()


@unittest.skipUnless(HAS_NUMPY, "numpy が要る")
class ServoLinkTest(QuietTestCase):
    """演奏中に叩く（servo_link.py の ServoLink）。"""

    def make(self, tamb):
        import servo_link

        servo = FakeServo()
        with (
            mock.patch.object(servo_link, "open_servo", lambda: servo),
            mock.patch.object(servo_link, "HeightTambourine", lambda s: tamb),
        ):
            link = servo_link.ServoLink(FakeFollower())
        return link, servo

    def test_close_drops_pending_hits(self):
        tamb = FakeTambourine(hit_sec=0.2)
        link, servo = self.make(tamb)
        for beat in FakeFollower.hit_beats:  # 叩くのに 0.2 秒かかるので、たまる
            link.send_hit(beat, 50)
        self.assertTrue(wait_until(lambda: any(c[0] == "hit" for c in tamb.calls) or len(tamb.calls) > 1))
        link.close()
        n = len(tamb.calls)
        time.sleep(0.5)
        self.assertEqual(len(tamb.calls), n)  # 止めたあとは動かない
        self.assertLess(sum(c[0] == "hit" for c in tamb.calls), len(FakeFollower.hit_beats))
        self.assertEqual(tamb.calls[-1], ("prepare", 20))
        self.assertTrue(servo.closed)

    def test_keeps_going_after_pwm_error(self):
        tamb = FakeTambourine(fail_first_hit=True)
        link, _ = self.make(tamb)
        link.send_hit(8.0, 50)  # これは失敗する
        link.send_hit(10.0, 50)
        self.assertTrue(wait_until(lambda: any(c[0] == "hit" for c in tamb.calls)))
        link.close()


@unittest.skipUnless(HAS_NUMPY, "numpy が要る")
@unittest.skipUnless(hasattr(signal, "SIGHUP"), "Linux と Mac だけ")
class StopOnHangupTest(unittest.TestCase):
    """height_tambourine.stop_on_hangup()。別のプロセスで動かして、合図を送る。"""

    SCRIPT = (
        "import sys, time\n"
        "from height_tambourine import stop_on_hangup\n"
        "stop_on_hangup()\n"
        "try:\n"
        "    print('ready', flush=True)\n"
        "    time.sleep(10)\n"
        "except KeyboardInterrupt:\n"
        "    open(sys.argv[1], 'w').write('cleaned')\n"  # 後始末を通った印
    )

    def run_with(self, sig, ignore_hup=False, timeout=5):
        import tempfile

        mark = os.path.join(tempfile.mkdtemp(), "cleaned")
        pre = "import signal; signal.signal(signal.SIGHUP, signal.SIG_IGN)\n" if ignore_hup else ""
        proc = subprocess.Popen(
            [sys.executable, "-c", pre + self.SCRIPT, mark], cwd=ROOT, stdout=subprocess.PIPE, text=True
        )
        self.assertEqual(proc.stdout.readline().strip(), "ready")
        proc.send_signal(sig)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        cleaned = os.path.exists(mark)
        if cleaned:
            os.remove(mark)
        return cleaned

    def test_sigterm(self):
        self.assertTrue(self.run_with(signal.SIGTERM))

    def test_sighup(self):
        self.assertTrue(self.run_with(signal.SIGHUP))

    def test_nohup_keeps_running(self):
        """nohup（SIGHUP を無視する設定）で起動したときは、ssh が切れても止まらない。"""
        self.assertFalse(self.run_with(signal.SIGHUP, ignore_hup=True, timeout=1))


if __name__ == "__main__":
    unittest.main()
