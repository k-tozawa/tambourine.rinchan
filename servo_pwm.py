#!/usr/bin/env python3
"""
Linux の sysfs PWM (1ch) でサーボを動かし、タンバリンを叩く。
Radxa ROCK Pi 4B と Raspberry Pi (3/4/5/Zero) で動く。

- 依存ライブラリなし (標準ライブラリのみ)
- 基板は /proc/device-tree/model から自動判別して PWM チップとチャネルを選ぶ
    ROCK Pi 4B     : PWM0  = pin 11       (rsetup で "Enable PWM0" overlay)
    Raspberry Pi 5 : GPIO18 = pin 12, ch2 (config.txt に dtoverlay=pwm-2chan)
    Raspberry Pi 4以前: GPIO18 = pin 12, ch0 (config.txt に dtoverlay=pwm-2chan)
  手動指定: --chip N --channel M、または環境変数 TAMBOURINE_PWM=N:M
- Radxa は pwm グループ、RasPi は gpio グループに入っていれば sudo 不要

叩く間隔・タイミングはこのモジュールでは管理しない。
別アプリ (sample_app.py など) から `Tambourine.hit(strength)` を呼ぶ。

CLI:
    python3 servo_pwm.py hit 0.8                      # 強さ 0.8 で 1 回叩く
    python3 servo_pwm.py hit 1.0 --max-swing 90       # 振り幅を変えて試す
    python3 servo_pwm.py hit 1.0 --speed 200 --count 3  # サーボが遅いとき
    python3 servo_pwm.py angle 90         # 角度指定 (調整用)
    python3 servo_pwm.py pulse 1500       # パルス幅 [us] 指定 (調整用)
    python3 servo_pwm.py sweep            # 0 -> 180 -> 0 (可動範囲確認用)
"""

import argparse
import os
import time

PWM_ROOT = "/sys/class/pwm"

# 基板ごとの既定 PWM。model は /proc/device-tree/model に含まれる文字列 (大文字小文字無視)。
# 上から順に試すので、より具体的なものを先に置く。
# device は /sys/class/pwm/pwmchipN/device のリンク先ディレクトリ名 (末尾一致)。
# pwmchip の番号は overlay の有効化状況で変わるのでアドレスで探す。
BOARD_PROFILES = [
    {
        "model": "rock pi 4",
        "device": "ff420000.pwm",          # RK3399 PWM0
        "channel": 0,
        "pin": "pin 11 (PWM0)",
        "setup": "sudo rsetup -> Overlays -> Enable PWM0 -> 再起動",
    },
    {
        "model": "raspberry pi 5",
        "device": "1f00098000.pwm",        # RP1 PWM0。GPIO12/13/18/19 = ch0/1/2/3
        "channel": 2,                      # GPIO18 (pinctrl で PWM になっている GPIO があればそちら)
        "pin": "GPIO18 (pin 12)",
        "gpio_channels": {12: 0, 13: 1, 18: 2, 19: 3},
        "setup": "/boot/firmware/config.txt に dtoverlay=pwm-2chan を追記して再起動 "
                 "(GPIO12/13 に出すなら dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4)",
    },
    {
        "model": "raspberry pi",           # Pi 4 / 3 / Zero (BCM283x PWM)
        "device": "20c000.pwm",            # fe20c000 / 3f20c000 / 20200000 (末尾一致)
        "channel": 0,                      # GPIO18
        "pin": "GPIO18 (pin 12)",
        "gpio_channels": {12: 0, 13: 1, 18: 0, 19: 1},
        "setup": "/boot/firmware/config.txt (古い OS は /boot/config.txt) に "
                 "dtoverlay=pwm-2chan を追記して再起動",
    },
]


def detect_pwm_gpio(prof: dict) -> tuple[int, int] | None:
    """
    Raspberry Pi で `pinctrl get` を読み、PWM 機能になっている GPIO から
    (gpio, channel) を返す。pinctrl が無い / PWM の GPIO が無ければ None。
    """
    gpios = prof.get("gpio_channels")
    if not gpios:
        return None
    try:
        import subprocess
        out = subprocess.run(
            ["pinctrl", "get", ",".join(str(g) for g in gpios)],
            capture_output=True, text=True, timeout=2,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    # 例: "12: a0    pn | lo // GPIO12 = PWM0_CHAN0"
    for line in out.splitlines():
        head, _, func = line.partition("=")
        if "PWM" not in func.upper():
            continue
        try:
            gpio = int(head.split(":")[0].strip())
        except ValueError:
            continue
        if gpio in gpios:
            return gpio, gpios[gpio]
    return None


def _write(path: str, value) -> None:
    with open(path, "w") as f:
        f.write(str(value))


def board_model() -> str:
    try:
        with open("/proc/device-tree/model", "rb") as f:
            return f.read().rstrip(b"\0").decode(errors="replace")
    except OSError:
        return ""


def board_profile() -> dict | None:
    model = board_model().lower()
    for prof in BOARD_PROFILES:
        if prof["model"] in model:
            return prof
    return None


def list_chips() -> dict[int, str]:
    """{chip番号: device ディレクトリ名}"""
    chips = {}
    if not os.path.isdir(PWM_ROOT):
        return chips
    for name in sorted(os.listdir(PWM_ROOT)):
        if name.startswith("pwmchip"):
            dev = os.path.realpath(f"{PWM_ROOT}/{name}/device")
            chips[int(name[len("pwmchip"):])] = os.path.basename(dev)
    return chips


def find_pwm() -> tuple[int, int]:
    """
    (chip, channel) を決める。優先順位:
      1. 環境変数 TAMBOURINE_PWM="chip:channel"
      2. 基板プロファイル (device 名の末尾一致)
      3. pwmchip が 1 つしか無ければそれ (channel 0)
    """
    env = os.environ.get("TAMBOURINE_PWM")
    if env:
        chip, _, ch = env.partition(":")
        return int(chip), int(ch or 0)

    chips = list_chips()
    prof = board_profile()
    if prof:
        for n, dev in chips.items():
            if dev.endswith(prof["device"]):
                found = detect_pwm_gpio(prof)
                return n, (found[1] if found else prof["channel"])
        raise FileNotFoundError(
            f"{board_model()}: {prof['device']} の pwmchip が見つかりません "
            f"(あるのは {chips or 'なし'})。\n  設定: {prof['setup']}"
        )
    if len(chips) == 1:
        return next(iter(chips)), 0
    raise FileNotFoundError(
        f"基板 '{board_model()}' は未対応です。--chip/--channel か "
        f"TAMBOURINE_PWM=chip:channel で指定してください (ある pwmchip: {chips})"
    )


def find_chip(device_name: str | None = None) -> int:
    """後方互換: チップ番号だけ返す。"""
    if device_name:
        for n, dev in list_chips().items():
            if dev.endswith(device_name):
                return n
        raise FileNotFoundError(f"{device_name} の pwmchip が見つかりません")
    return find_pwm()[0]


# ---------------------------------------------------------------------------
# 低レベル: サーボ
# ---------------------------------------------------------------------------

class Servo:
    """
    sysfs PWM を使ったホビーサーボ制御。

    period_us   : PWM 周期 [us]。ホビーサーボは 20000us (50Hz) が標準。
    min_pulse_us: 0度 のときのパルス幅 [us]。SG90 等は 500〜1000 程度。
    max_pulse_us: max_angle のときのパルス幅 [us]。2000〜2500 程度。
    max_angle   : 可動範囲の最大角 [deg]。通常 180。
    """

    def __init__(
        self,
        chip: int | None = None,
        channel: int | None = None,
        period_us: int = 20000,
        min_pulse_us: int = 500,
        max_pulse_us: int = 2500,
        max_angle: float = 180.0,
        hold_on_exit: bool = True,
    ):
        """
        hold_on_exit: True なら close() 後も PWM を出し続け、最後の角度を保持する
                      (棒を付けていると脱力した瞬間に自重で打面に落ちるため)。
                      False なら PWM を止めて脱力させる。
        """
        self.hold_on_exit = hold_on_exit
        if chip is None:
            auto_chip, auto_ch = find_pwm()
            chip = auto_chip
            if channel is None:
                channel = auto_ch
        if channel is None:
            channel = 0
        self.chip = chip
        self.chip_path = f"{PWM_ROOT}/pwmchip{chip}"
        self.pwm_path = f"{self.chip_path}/pwm{channel}"
        self.channel = channel
        self.period_ns = period_us * 1000
        self.min_pulse_ns = min_pulse_us * 1000
        self.max_pulse_ns = max_pulse_us * 1000
        self.max_angle = max_angle
        self._exported_here = False

        if not os.path.isdir(self.chip_path):
            raise FileNotFoundError(f"{self.chip_path} がありません。")

    # ---- lifecycle -------------------------------------------------------

    def open(self) -> "Servo":
        if not os.path.isdir(self.pwm_path):
            _write(f"{self.chip_path}/export", self.channel)
            self._exported_here = True

        # export 直後は root 所有で、udev (Radxa: 99-radxa-pwm.rules, RasPi: 99-com.rules)
        # がグループに chown するまで書けない。書き込み可能になるまで待つ。
        period_path = f"{self.pwm_path}/period"
        deadline = time.monotonic() + 3.0
        while not os.access(period_path, os.W_OK):
            if time.monotonic() > deadline:
                self.close()
                raise PermissionError(
                    f"{period_path} に書き込めません。Radxa なら pwm グループ、"
                    f"RasPi なら gpio グループに入っているか確認するか、sudo で実行してください。"
                )
            time.sleep(0.02)

        try:
            # enable 中に period を変えると EINVAL になることがあるので一旦止める
            self._try_write("enable", 0)
            # duty > period にならないよう duty を先に 0 にしてから period を設定
            self._try_write("duty_cycle", 0)
            _write(period_path, self.period_ns)
            self._try_write("polarity", "normal")
            _write(f"{self.pwm_path}/enable", 1)
        except OSError:
            self.close()
            raise
        return self

    def close(self, unexport: bool = True) -> None:
        if self.hold_on_exit:
            return  # PWM を出したままにして角度を保持 (export も残す)
        self._try_write("enable", 0)
        if unexport and self._exported_here:
            self._try_write("../unexport", self.channel)

    def release(self) -> None:
        """PWM を止めて脱力させる (hold_on_exit に関係なく)。"""
        self.hold_on_exit = False
        self.close()

    def __enter__(self) -> "Servo":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    def _try_write(self, name: str, value) -> None:
        try:
            _write(f"{self.pwm_path}/{name}", value)
        except OSError:
            pass

    # ---- control ---------------------------------------------------------

    def set_pulse_us(self, pulse_us: float) -> None:
        """パルス幅 [us] を直接指定する。"""
        ns = int(pulse_us * 1000)
        ns = max(self.min_pulse_ns, min(self.max_pulse_ns, ns))
        _write(f"{self.pwm_path}/duty_cycle", ns)

    def set_angle(self, angle: float) -> None:
        """角度 [deg] を指定する (0 〜 max_angle にクリップ)。"""
        angle = max(0.0, min(self.max_angle, angle))
        ratio = angle / self.max_angle
        ns = self.min_pulse_ns + (self.max_pulse_ns - self.min_pulse_ns) * ratio
        _write(f"{self.pwm_path}/duty_cycle", int(ns))

    def move_to(self, angle: float, speed_deg_per_s: float, start: float) -> None:
        """start から angle まで speed_deg_per_s でゆっくり動かす。"""
        step_s = 0.02  # 50Hz に合わせる
        step_deg = speed_deg_per_s * step_s
        cur = start
        direction = 1 if angle >= start else -1
        while (angle - cur) * direction > 0:
            cur += step_deg * direction
            if (angle - cur) * direction < 0:
                cur = angle
            self.set_angle(cur)
            time.sleep(step_s)
        self.set_angle(angle)


# ---------------------------------------------------------------------------
# 高レベル: タンバリンを叩く
# ---------------------------------------------------------------------------

# 実機 (Pi 5 + DS3225 + 28mm x 30cm の棒、軸〜先端 29 cm) で決めた運用値 (2026-10-15)。
# 別の機構に変えたら README の「接触角を測って強さの範囲を決める」の手順で測り直す。
DEFAULTS = {
    "mode": "speed",         # 強さは接近速度で表現。打点は rest + max_swing に固定
    "rest": 45.0,            # 待機角 [deg]。水平 (60) から 15 度上
    "min_swing": 20.0,       # swing モードで強さ 0 の振り幅 [deg] (= 接触角ちょうど)
    "max_swing": 25.0,       # 打点 = 45 + 25 = 70 [deg] (接触角 + 5)
    "contact": 65.0,         # 棒が打面に触れるサーボ角 [deg]
    "extra_hold": 0.0,       # 打面に触れてから戻すまでの余裕 [s]
    "speed": 100.0,          # 棒付きサーボの実測速度 [deg/s] (20 度に約 0.2 秒)
    "min_speed": 40.0,       # speed モード: 強さ 0 の接近速度 [deg/s]
    "max_speed": 100.0,      # speed モード: 強さ 1 未満の上限 [deg/s]。1.0 は一発指定 (全速)
    "over_swing": 15.0,      # 強さが 1.0 を超えた分 1.0 ごとに打点を何度奥にするか [deg]
}


class Tambourine:
    """
    サーボでタンバリンを叩く。タイミングは呼び出し側が管理する。

    強さの表現は 2 方式ある (mode):
      "swing" : 打点の深さで表現。強いほど接触点より奥を狙い、減速せず当たる (既定)
      "speed" : 打点は固定し、待機→打点の移動速度で表現。強さ 1.0 は一発指定 (サーボ最高速)、
                それ以下は min_speed_dps〜max_speed_dps で角度を刻んで送り、ゆっくり当てる

    rest_angle      : 待機位置 [deg]
    min_swing       : strength=0.0 のときの振り幅 [deg] (rest_angle からの差)
    max_swing       : strength=1.0 のときの振り幅 [deg]
    servo_speed_dps : サーボの実測速度 [deg/s]。打点で止まる時間 = 振り幅 / 速度 + extra_hold_s。
                      SG90 は無負荷で 500〜600 deg/s だが、アームを付けると落ちるので 300 を既定にする。
                      打点に届く前に戻ってしまうなら小さく、打点で止まりすぎるなら大きくする。
    extra_hold_s    : 打点に着いてから戻るまでの余裕 [s]
    return_s        : 戻り待ち秒数 (0 なら待たずに返る)
    mode            : "swing" か "speed"
    min_speed_dps   : speed モードで強さ 0.0 のときの移動速度 [deg/s]
    max_speed_dps   : speed モードで強さ 1.0 未満の上限速度 [deg/s]。1.0 は一発指定になる
    contact_angle   : 棒が打面に触れる角度 [deg]。指定すると「接触角に届く時間」で戻し始めるので、
                      打点を奥に取ってもサーボが打面を押し続けない (ストール防止)。
                      None なら従来どおり目標角に届く時間まで待つ。

    実機でアーム長・サーボの速さに合わせて rest_angle / max_swing / servo_speed_dps を調整する。
    """

    def __init__(
        self,
        servo: Servo,
        rest_angle: float = DEFAULTS["rest"],
        min_swing: float = DEFAULTS["min_swing"],
        max_swing: float = DEFAULTS["max_swing"],
        servo_speed_dps: float = DEFAULTS["speed"],
        extra_hold_s: float = DEFAULTS["extra_hold"],
        return_s: float = 0.0,
        mode: str = DEFAULTS["mode"],
        min_speed_dps: float = DEFAULTS["min_speed"],
        max_speed_dps: float = DEFAULTS["max_speed"],
        contact_angle: float | None = DEFAULTS["contact"],
        over_swing: float = DEFAULTS["over_swing"],
    ):
        if mode not in ("swing", "speed"):
            raise ValueError(f"mode は swing か speed: {mode}")
        if contact_angle is not None and contact_angle <= rest_angle:
            raise ValueError(f"contact_angle ({contact_angle}) は rest_angle ({rest_angle}) より大きく")
        self.contact_angle = contact_angle
        self.servo = servo
        self.rest_angle = rest_angle
        self.min_swing = min_swing
        self.max_swing = max_swing
        self.servo_speed_dps = servo_speed_dps
        self.extra_hold_s = extra_hold_s
        self.return_s = return_s
        self.mode = mode
        self.min_speed_dps = min_speed_dps
        self.max_speed_dps = max_speed_dps
        self.over_swing = over_swing

    def rest(self) -> None:
        """待機位置へ。"""
        self.servo.set_angle(self.rest_angle)

    def swing(self, strength: float) -> float:
        """
        strength に対応する振り幅 [deg]。
        swing モード: 0〜1 で min_swing〜max_swing。speed モード: 1 以下は常に max_swing。
        1.0 を超えた分は両モードとも 1.0 ごとに over_swing 度だけ打点を奥にする
        (目標が遠いほどサーボが減速せずに当たるので強くなる)。
        """
        s = max(0.0, strength)
        over = max(0.0, s - 1.0) * self.over_swing
        if self.mode == "speed":
            return self.max_swing + over
        base = self.min_swing + (self.max_swing - self.min_swing) * min(1.0, s)
        return base + over

    def strike_angle(self, strength: float) -> float:
        return self.rest_angle + self.swing(strength)

    def approach_speed(self, strength: float) -> float | None:
        """speed モードでの移動速度 [deg/s]。None は一発指定 (サーボ最高速)。"""
        if self.mode != "speed":
            return None
        s = max(0.0, min(1.0, strength))
        if s >= 1.0:
            return None
        return self.min_speed_dps + (self.max_speed_dps - self.min_speed_dps) * s

    def travel(self, strength: float) -> float:
        """戻し始めるまでに実際に動く角度 [deg]。接触角があればそこまで、無ければ打点まで。"""
        swing = self.swing(strength)
        if self.contact_angle is None:
            return swing
        return min(swing, self.contact_angle - self.rest_angle)

    def hold_time(self, strength: float) -> float:
        """打点で止まる秒数。サーボが打面 (または打点) に届くまでの時間 + 余裕。"""
        return self.travel(strength) / self.servo_speed_dps + self.extra_hold_s

    def hit(self, strength: float = 1.0) -> float:
        """
        強さ strength (0.0〜1.0) で 1 回叩き、待機位置に戻る。
        打点に届くまでブロックする (swing モード既定値で 0.08〜0.26 秒、
        speed モードは移動速度しだいで最長 振り幅/min_speed_dps 秒)。
        戻り値はブロックした秒数。
        """
        t0 = time.monotonic()
        target = self.strike_angle(strength)
        speed = self.approach_speed(strength)
        if speed is None:
            self.servo.set_angle(target)
            time.sleep(self.hold_time(strength))
        else:
            # 角度を刻んで送り、サーボに追従させる。刻みは PWM 周期に合わせる。
            # サーボは刻みに数度遅れて追従するので、接触角で止めると届かない。
            # 打点 (接触角 + 数度) まで送って確実に当て、すぐ戻す。
            self._ramp(self.rest_angle, target, speed)
            time.sleep(self.extra_hold_s)
        self.rest()
        if self.return_s > 0:
            time.sleep(self.return_s)
        return time.monotonic() - t0

    def _ramp(self, start: float, end: float, speed_dps: float) -> None:
        step_s = max(self.servo.period_ns / 1e9, 0.003)
        total = abs(end - start)
        n = max(1, int(total / (speed_dps * step_s)))
        t_next = time.monotonic()
        for i in range(1, n + 1):
            self.servo.set_angle(start + (end - start) * i / n)
            t_next += step_s
            dt = t_next - time.monotonic()
            if dt > 0:
                time.sleep(dt)

    def cycle_time(self, strength: float) -> float:
        """叩いて待機位置に戻りきるまでの目安 [s]。連打の最短間隔。"""
        speed = self.approach_speed(strength)
        travel = self.travel(strength)
        if speed is None:
            return 2 * travel / self.servo_speed_dps + self.extra_hold_s
        # speed モードは打点まで刻んで送るので行きは全振り幅、帰りは接触角から
        return self.swing(strength) / speed + travel / self.servo_speed_dps + self.extra_hold_s


# ---------------------------------------------------------------------------
# CLI (調整・動作確認用)
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="sysfs PWM servo / tambourine (ROCK Pi 4B, Raspberry Pi)")
    p.add_argument("--chip", type=int, default=None,
                   help="pwmchip 番号 (省略時は基板から自動検出)")
    p.add_argument("--channel", type=int, default=None,
                   help="チャネル番号 (省略時は基板から自動検出)")
    p.add_argument("--period-us", type=int, default=20000,
                   help="PWM 周期 [us]。既定 20000 (50Hz)。DS3225 等のデジタルサーボは "
                        "3000 (333Hz) まで試せる。アナログサーボでは変えない")
    p.add_argument("--min-us", type=int, default=500, help="0度のパルス幅 [us]")
    p.add_argument("--max-us", type=int, default=2500, help="最大角のパルス幅 [us]")
    p.add_argument("--max-angle", type=float, default=180.0)

    sub = p.add_subparsers(dest="cmd", required=True)

    s_hit = sub.add_parser("hit", help="指定の強さで 1 回叩く")
    s_hit.add_argument("strength", type=float, nargs="?", default=1.0,
                       help="0.0〜1.0。1.0 を超えると 1.0 ごとに打点が --over-swing 度奥になる (例 1.5, 2.0)")
    s_hit.add_argument("--rest", type=float, default=DEFAULTS["rest"], help="待機角 [deg]")
    s_hit.add_argument("--min-swing", type=float, default=DEFAULTS["min_swing"], help="強さ0の振り幅 [deg]")
    s_hit.add_argument("--max-swing", type=float, default=DEFAULTS["max_swing"], help="強さ1の振り幅 [deg]")
    s_hit.add_argument("--speed", type=float, default=DEFAULTS["speed"], help="サーボ速度 [deg/s]")
    s_hit.add_argument("--extra-hold", type=float, default=DEFAULTS["extra_hold"], help="打点での余裕 [s]")
    s_hit.add_argument("--count", type=int, default=1, help="確認用に連続で叩く回数")
    s_hit.add_argument("--mode", choices=["swing", "speed"], default=DEFAULTS["mode"],
                       help="swing: 打点の深さで強弱 / speed: 打点固定で移動速度で強弱")
    s_hit.add_argument("--min-speed", type=float, default=DEFAULTS["min_speed"],
                       help="speed モードで強さ0の移動速度 [deg/s]")
    s_hit.add_argument("--max-speed", type=float, default=DEFAULTS["max_speed"],
                       help="speed モードで強さ1未満の上限速度 [deg/s]")
    p.add_argument("--release", action="store_true",
                   help="終了時に PWM を止めて脱力させる (既定は最後の角度を保持し続ける)")
    s_hit.add_argument("--over-swing", type=float, default=DEFAULTS["over_swing"],
                       help="強さ 1.0 超の 1.0 ごとに打点を奥にする角度 [deg]")
    s_hit.add_argument("--contact", type=float, default=DEFAULTS["contact"],
                       help="棒が打面に触れる角度 [deg]。指定するとそこに届いた時点で戻す (押し付け防止)")

    s_angle = sub.add_parser("angle", help="指定角度へ動かして保持")
    s_angle.add_argument("deg", type=float)
    s_angle.add_argument("--hold", type=float, default=1.0, help="保持秒数")

    s_pulse = sub.add_parser("pulse", help="パルス幅[us]を直接指定")
    s_pulse.add_argument("us", type=float)
    s_pulse.add_argument("--hold", type=float, default=1.0)

    s_sweep = sub.add_parser("sweep", help="0→max→0 をゆっくり往復")
    s_sweep.add_argument("--speed", type=float, default=90.0, help="deg/s")

    sub.add_parser("info", help="基板・PWM チップの検出結果を表示")

    a = p.parse_args()

    if a.cmd == "info":
        prof = board_profile()
        print(f"model   : {board_model() or '(不明)'}")
        print(f"profile : {prof['model'] + ' / ' + prof['pin'] if prof else '(未対応)'}")
        print(f"pwmchips: {list_chips() or 'なし'}")
        if prof and prof.get("gpio_channels"):
            found = detect_pwm_gpio(prof)
            print(f"pinctrl : {'GPIO%d = PWM -> ch%d' % found if found else 'PWM になっている GPIO なし'}")
        try:
            chip, ch = (a.chip, a.channel or 0) if a.chip is not None else find_pwm()
            print(f"use     : pwmchip{chip} / pwm{ch}")
        except FileNotFoundError as e:
            print(f"use     : 未検出\n{e}")
        return

    with Servo(
        chip=a.chip,
        channel=a.channel,
        period_us=a.period_us,
        min_pulse_us=a.min_us,
        max_pulse_us=a.max_us,
        max_angle=a.max_angle,
        hold_on_exit=not a.release,
    ) as servo:
        if a.cmd == "hit":
            t = Tambourine(servo, rest_angle=a.rest,
                           min_swing=a.min_swing, max_swing=a.max_swing,
                           servo_speed_dps=a.speed, extra_hold_s=a.extra_hold,
                           mode=a.mode, min_speed_dps=a.min_speed,
                           max_speed_dps=a.max_speed, contact_angle=a.contact,
                           over_swing=a.over_swing)
            sp = t.approach_speed(a.strength)
            print(f"mode={a.mode} strength={a.strength:.2f} rest={a.rest:.0f}deg "
                  f"strike={t.strike_angle(a.strength):.0f}deg "
                  f"contact={'-' if a.contact is None else f'{a.contact:.0f}deg'} "
                  f"approach={'max' if sp is None else f'{sp:.0f}deg/s'} "
                  f"hold={t.hold_time(a.strength):.2f}s "
                  f"cycle>={t.cycle_time(a.strength):.2f}s")
            t.rest()
            time.sleep(0.5)
            for i in range(a.count):
                t.hit(a.strength)
                if i < a.count - 1:
                    time.sleep(t.cycle_time(a.strength))
            time.sleep(0.5)
        elif a.cmd == "angle":
            servo.set_angle(a.deg)
            time.sleep(a.hold)
        elif a.cmd == "pulse":
            servo.set_pulse_us(a.us)
            time.sleep(a.hold)
        elif a.cmd == "sweep":
            servo.set_angle(0)
            time.sleep(0.5)
            servo.move_to(a.max_angle, a.speed, start=0)
            servo.move_to(0, a.speed, start=a.max_angle)


if __name__ == "__main__":
    main()
