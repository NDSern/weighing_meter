"""
D2008 Electronic Weighing Indicator - Data Reader
==================================================
Giao thức: TF=0 (Continuous mode)
Cổng:      RS232 (9600 baud, 8N1)

Cài đặt thư viện cần thiết:
    pip install pyserial

Cấu hình trên cân D2008:
    - Vào Setting > PSt 01
    - Đặt bt = 9600 (hoặc tốc độ bạn chọn)
    - Đặt TF = 0
    - Đặt Jn = nonE (không parity)
"""

import serial
import fcntl
import os
import time
import sqlite3
import threading
from collections import Counter, deque
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, Callable

from config import (
    SCALE_READER_MAX_OPEN_ATTEMPTS,
    SCALE_READER_RECONNECT_INITIAL_SECONDS,
    SCALE_READER_RECONNECT_MAX_SECONDS,
    SCALE_READER_STALL_REPEAT_SECONDS,
    SCALE_READER_STALL_SECONDS,
    SCALE_DATA_RETENTION_DAYS,
    SQLITE_PASSIVE_CHECKPOINT_SECONDS,
    SQLITE_TRUNCATE_CHECKPOINT_SECONDS,
    SQLITE_WAL_TRUNCATE_BYTES,
)


# ─────────────────────────────────────────────
#  CẤU HÌNH — chỉnh sửa theo thực tế
# ─────────────────────────────────────────────
SERIAL_PORT   = "/dev/ttyS6"       # Windows: "COM3", Linux: "/dev/ttyUSB0"
BAUD_RATE     = 9600
DB_FILE       = "scale_data"
SERIAL_DUMP_FILE = None
LOG_INTERVAL  = 1.0          # Persist at 1 Hz; session logic still sees every frame

# Stability detection
STABLE_COUNT     = 10        # Consecutive readings required for software stability
EXACT_STABLE_COUNT = 5       # Exact repeated readings required for fast stability
STABLE_TOLERANCE = 20.0      # kg — max spread to be considered stable
# ─────────────────────────────────────────────


@dataclass
class WeightFrame:
    """Dữ liệu một frame cân D2008 (TF=0, 12 byte)"""
    raw_bytes:    bytes
    sign:         str        # '+' hoặc '-'
    weight:       float      # Giá trị cân (đã có dấu thập phân)
    decimal_pos:  int        # Số chữ số thập phân (0~4)
    checksum_ok:  bool
    digits_str:   str        # Raw 6-digit string (for overload detection)
    status:       str = "UNSTABLE"  # STABLE / UNSTABLE / OVERLOAD
    stable_weight: Optional[float] = None  # Mode of qualifying window, newest wins ties
    stability_rule: Optional[str] = None  # exact_5 / spread_10
    same_weight_count: int = 0
    timestamp:    datetime = field(default_factory=datetime.now)

    @property
    def is_valid(self) -> bool:
        return self.checksum_ok and self.status != "OVERLOAD"

    def __str__(self):
        sign_str = "-" if self.sign == '-' else ""
        return (f"[{self.timestamp.strftime('%H:%M:%S.%f')[:12]}] "
                f"Weight: {sign_str}{self.weight:.{self.decimal_pos}f} kg  "
                f"| {self.status:<10} "
                f"| Checksum: {'OK' if self.checksum_ok else 'FAIL'}")


class D2008Parser:
    """
    Parser cho giao thức TF=0 của D2008

    Cấu trúc frame 12 byte:
      Byte 1:  0x02 (XON - start)
      Byte 2:  0x2B(+) hoặc 0x2D(-) (dấu)
      Byte 3-8: 6 chữ số ASCII (giá trị cân, không có dấu thập phân)
      Byte 9:  Vị trí thập phân (0x30=0, 0x31=1, ... 0x34=4)
      Byte 10: Verify high nibble (ASCII)
      Byte 11: Verify low nibble  (ASCII)
      Byte 12: 0x03 (XOFF - end)

    Verify = XOR(byte2, byte3, ..., byte9)
      - Nếu nibble <= 9: gửi nibble + 0x30
      - Nếu nibble >= A: gửi nibble + 0x37
    """

    FRAME_SIZE  = 12
    START_BYTE  = 0x02
    END_BYTE    = 0x03

    def __init__(self):
        self._buffer = bytearray()

    def feed(self, data: bytes) -> list[WeightFrame]:
        """Nạp bytes mới, trả về danh sách các frame hoàn chỉnh đã parse."""
        self._buffer.extend(data)
        frames = []

        while len(self._buffer) >= self.FRAME_SIZE:
            # Tìm byte START
            start_idx = self._buffer.find(self.START_BYTE)
            if start_idx == -1:
                self._buffer.clear()
                break

            # Bỏ rác trước start byte
            if start_idx > 0:
                self._buffer = self._buffer[start_idx:]

            # Đủ dữ liệu cho 1 frame chưa?
            if len(self._buffer) < self.FRAME_SIZE:
                break

            # Kiểm tra END byte đúng vị trí
            candidate = self._buffer[:self.FRAME_SIZE]
            if candidate[-1] != self.END_BYTE:
                # Frame lỗi, bỏ START byte, tìm tiếp
                self._buffer = self._buffer[1:]
                continue

            frame = self._parse_frame(bytes(candidate))
            if frame:
                frames.append(frame)

            self._buffer = self._buffer[self.FRAME_SIZE:]

        return frames

    def _parse_frame(self, raw: bytes) -> Optional[WeightFrame]:
        """Parse 12 byte thành WeightFrame."""
        try:
            # Byte 2: dấu
            if raw[1] == 0x2B:
                sign = '+'
            elif raw[1] == 0x2D:
                sign = '-'
            else:
                return None

            # Byte 3-8: 6 chữ số ASCII (không thập phân)
            digits_str = raw[2:8].decode('ascii')
            if not digits_str.isdigit():
                return None
            raw_value = int(digits_str)

            # Byte 9: vị trí thập phân
            decimal_pos = raw[8] - 0x30
            if not (0 <= decimal_pos <= 4):
                return None
            weight = raw_value / (10 ** decimal_pos)

            # Byte 10-11: verify
            checksum_ok = self._verify(raw)

            return WeightFrame(
                raw_bytes=raw,
                sign=sign,
                weight=weight if sign == '+' else -weight,
                decimal_pos=decimal_pos,
                checksum_ok=checksum_ok,
                digits_str=digits_str,
            )
        except Exception:
            return None

    @staticmethod
    def _verify(raw: bytes) -> bool:
        """Kiểm tra XOR checksum theo tài liệu D2008."""
        # XOR byte 2..9 (index 1..8)
        xor_val = 0
        for b in raw[1:9]:
            xor_val ^= b

        high_nibble = (xor_val >> 4) & 0x0F
        low_nibble  = xor_val & 0x0F

        # Encode nibble thành ASCII
        def encode_nibble(n):
            return n + 0x30 if n <= 9 else n + 0x37

        expected_high = encode_nibble(high_nibble)
        expected_low  = encode_nibble(low_nibble)

        return raw[9] == expected_high and raw[10] == expected_low


class ScaleDatabase:
    """Lưu dữ liệu cân vào SQLite."""

    def __init__(self, db_file: str):
        self.db_file = None
        self.db_dir = None if db_file.endswith(".db") else db_file
        self._fixed_db_file = db_file if self.db_dir is None else None
        self._lock_file = None
        self._lock = threading.Lock()
        self._conn = None
        self._date = None
        self._last_retention = 0.0
        self._last_passive_checkpoint = 0.0
        self._last_truncate_checkpoint = 0.0
        self.last_maintenance_error = None
        if self.db_dir:
            os.makedirs(self.db_dir, exist_ok=True)
            self._lock_file = open(os.path.join(self.db_dir, ".scale_data.lock"), "a")
            fcntl.flock(self._lock_file, fcntl.LOCK_SH)
        if self._fixed_db_file:
            self._open(self._fixed_db_file)

    @staticmethod
    def path_for_date(db_dir, value):
        return os.path.join(db_dir, f"{value:%Y-%m-%d}.db")

    def _open(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.db_file = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._date = None if self._fixed_db_file else os.path.splitext(os.path.basename(path))[0]
        self._init_db()

    def _close_current_locked(self):
        if self._conn is None:
            return
        self._conn.commit()
        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self._conn.close()
        self._conn = None

    def _ensure_date_locked(self, timestamp):
        if self._fixed_db_file:
            return
        date_text = timestamp.strftime("%Y-%m-%d")
        if self._conn is not None and self._date == date_text:
            return
        self._close_current_locked()
        self._last_passive_checkpoint = 0.0
        self._last_truncate_checkpoint = 0.0
        self._open(self.path_for_date(self.db_dir, timestamp))

    def _init_db(self):
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS weight_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   TEXT    NOT NULL,
                weight_kg   REAL    NOT NULL,
                sign        TEXT    NOT NULL,
                decimal_pos INTEGER NOT NULL,
                checksum_ok INTEGER NOT NULL,
                status      TEXT    NOT NULL DEFAULT 'UNSTABLE'
            )
        """)
        self._conn.commit()
        print(f"[DB] Database sẵn sàng: {self.db_file}")

    def save(self, frame: WeightFrame):
        with self._lock:
            self._ensure_date_locked(frame.timestamp)
            self._conn.execute("""
                INSERT INTO weight_log
                    (timestamp, weight_kg, sign, decimal_pos, checksum_ok, status)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                frame.timestamp.isoformat(),
                frame.weight,
                frame.sign,
                frame.decimal_pos,
                int(frame.checksum_ok),
                frame.status,
            ))
            self._conn.commit()
            try:
                self._maintain_locked(time.time())
                self.last_maintenance_error = None
            except Exception as exc:
                self.last_maintenance_error = str(exc)

    def _maintain_locked(self, now):
        if now - self._last_retention >= 24 * 60 * 60:
            self._delete_expired_rows_locked(now)
            self._last_retention = now

        if now - self._last_passive_checkpoint >= SQLITE_PASSIVE_CHECKPOINT_SECONDS:
            if self._checkpoint_locked("PASSIVE")[0] == 0:
                self._last_passive_checkpoint = now

        wal_path = self.db_file + "-wal"
        wal_size = os.path.getsize(wal_path) if os.path.exists(wal_path) else 0
        if (
            now - self._last_truncate_checkpoint >= SQLITE_TRUNCATE_CHECKPOINT_SECONDS
            or wal_size >= SQLITE_WAL_TRUNCATE_BYTES
        ):
            if self._checkpoint_locked("TRUNCATE")[0] == 0:
                self._last_truncate_checkpoint = now

    def _delete_expired_rows_locked(self, now):
        cutoff = datetime.fromtimestamp(now - SCALE_DATA_RETENTION_DAYS * 86400).isoformat()
        while True:
            cursor = self._conn.execute(
                "DELETE FROM weight_log WHERE id IN (SELECT id FROM weight_log WHERE timestamp < ? LIMIT 10000)",
                (cutoff,),
            )
            self._conn.commit()
            if cursor.rowcount < 10000:
                return

    def _checkpoint_locked(self, mode):
        return self._conn.execute(f"PRAGMA wal_checkpoint({mode})").fetchone()

    def get_recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            if self._conn is None:
                return []
            old_row_factory = self._conn.row_factory
            self._conn.row_factory = sqlite3.Row
            try:
                rows = self._conn.execute("""
                    SELECT * FROM weight_log
                    ORDER BY id DESC LIMIT ?
                """, (limit,)).fetchall()
            finally:
                self._conn.row_factory = old_row_factory
        return [dict(r) for r in rows]

    def close(self):
        with self._lock:
            self._close_current_locked()
            if self._lock_file is not None:
                fcntl.flock(self._lock_file, fcntl.LOCK_UN)
                self._lock_file.close()
                self._lock_file = None


class D2008Reader:
    """
    Đọc dữ liệu từ cân D2008 qua RS232.

    Ví dụ sử dụng:
        reader = D2008Reader(port="COM3", baud=9600)
        reader.on_weight = lambda f: print(f)
        reader.start()
    """

    def __init__(
        self,
        port: str = SERIAL_PORT,
        baud: int = BAUD_RATE,
        db_file: str = DB_FILE,
        dump_file: Optional[str] = SERIAL_DUMP_FILE,
        log_interval: float = LOG_INTERVAL,
        stall_seconds: float = SCALE_READER_STALL_SECONDS,
        reconnect_initial_seconds: float = SCALE_READER_RECONNECT_INITIAL_SECONDS,
        reconnect_max_seconds: float = SCALE_READER_RECONNECT_MAX_SECONDS,
        max_open_attempts: int = SCALE_READER_MAX_OPEN_ATTEMPTS,
    ):
        self.port         = port
        self.baud         = baud
        self.dump_file    = dump_file
        self.log_interval = log_interval
        self.stall_seconds = stall_seconds
        self.reconnect_initial_seconds = reconnect_initial_seconds
        self.reconnect_max_seconds = reconnect_max_seconds
        self.max_open_attempts = max_open_attempts

        self._parser   = D2008Parser()
        self._db       = ScaleDatabase(db_file)
        self._serial   = None
        self._running  = False
        self._stop_event = threading.Event()
        self.state = "stopped"
        self.last_error = None
        self._thread   = None
        self._last_valid_monotonic = None
        self._outage_started_monotonic = None
        self._last_stall_report_monotonic = None
        self.stall_repeat_seconds = SCALE_READER_STALL_REPEAT_SECONDS
        self._data_announced = False
        self._reconnect_count = 0
        self._open_failures = 0
        self._last_log   = 0.0
        self._last_print = 0.0
        self._recent_weights = deque(maxlen=STABLE_COUNT)
        self._same_weight = None
        self._same_weight_count = 0
        self._prev_status = "UNSTABLE"

        # Callback — fires every ~1s for logging/display
        self.on_weight: Optional[Callable[[WeightFrame], None]] = None
        # Callback — fires on every frame for session logic
        self.on_frame: Optional[Callable[[WeightFrame], None]] = None
        # Callback — fires only on status transitions (STABLE↔UNSTABLE, OVERLOAD)
        self.on_status_change: Optional[Callable[[WeightFrame, str, str], None]] = None
        # Callback — fires for serial reader stalls and recoveries.
        self.on_health: Optional[Callable[[str, dict], None]] = None

        # Giá trị cân mới nhất (thread-safe read)
        self.latest: Optional[WeightFrame] = None

    def start(self):
        """Bắt đầu đọc (non-blocking, chạy background thread)."""
        self._stop_event.clear()
        self._running = True
        self.state = "starting"
        self._reconnect_count = 0
        self._open_failures = 0
        self._thread  = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print(f"[READER] Đang kết nối {self.port} @ {self.baud} baud...")

    def stop(self):
        """Dừng đọc."""
        self._running = False
        self._stop_event.set()
        try:
            if self._serial and self._serial.is_open:
                self._serial.close()
            if self._thread:
                self._thread.join(timeout=3)
                if self._thread.is_alive():
                    print("[WARNING] Reader thread did not stop within 3s")
        finally:
            self._db.close()
        print("[READER] Đã dừng.")

    def _run(self):
        if self.dump_file:
            try:
                self._run_from_dump_file(self.dump_file)
            finally:
                self._running = False
                self.state = "stopped"
            return

        delay = self.reconnect_initial_seconds
        try:
            while self._running:
                opened = False
                try:
                    self._serial = serial.Serial(
                        port=self.port,
                        baudrate=self.baud,
                        bytesize=serial.EIGHTBITS,
                        parity=serial.PARITY_NONE,
                        stopbits=serial.STOPBITS_ONE,
                        timeout=2,
                    )
                    opened = True
                    self._open_failures = 0
                    # Discard pre-gap samples so a reconnect cannot splice
                    # stale weights onto the new serial stream.
                    self._reset_stability_history()
                    self._parser = D2008Parser()
                    if self._outage_started_monotonic is None:
                        print(f"[READER] Kết nối thành công: {self.port}")
                    self.state = "running"
                    self._last_valid_monotonic = time.monotonic()
                    while self._running:
                        raw = self._serial.read(self._serial.in_waiting or 1)
                        now = time.monotonic()
                        if raw:
                            frames = self._parser.feed(raw)
                            valid_frame = False
                            for frame in frames:
                                if frame.checksum_ok:
                                    valid_frame = True
                                self._handle_frame(frame)
                            if valid_frame:
                                self._last_valid_monotonic = now
                                if not self._data_announced:
                                    self._data_announced = True
                                    print(f"[READER] Đang nhận dữ liệu: {self.port}")
                                if self._outage_started_monotonic is not None:
                                    outage_s = now - self._outage_started_monotonic
                                    self._emit_health("recovered", outage_seconds=outage_s)
                                    self._outage_started_monotonic = None
                                    self._reconnect_count = 0
                                delay = self.reconnect_initial_seconds
                                continue
                        if now - self._last_valid_monotonic >= self.stall_seconds:
                            self._mark_stalled("no checksum-valid frames")
                            break
                except (serial.SerialException, TypeError, OSError) as exc:
                    self.last_error = str(exc)
                    if opened:
                        # A failed read on an open port is transient; reconnect.
                        self._open_failures = 0
                    else:
                        # The port could not be opened at all (unplugged/absent).
                        self._open_failures += 1
                    if not opened and self._open_failures >= self.max_open_attempts:
                        self.state = "failed"
                        self.last_error = (
                            f"serial port unavailable after {self._open_failures} attempts: {exc}"
                        )
                        self._emit_health(
                            "failed",
                            reason=self.last_error,
                        )
                        print(
                            f"[ERROR] Scale reader failed: serial port unavailable after "
                            f"{self._open_failures} attempts: {exc}"
                        )
                        break
                    self._mark_stalled(str(exc))
                except Exception as exc:
                    # An unexpected error must never kill the reader silently:
                    # surface it as a failure and let the health path see it.
                    self.last_error = f"unexpected: {exc}"
                    self.state = "failed"
                    self._emit_health("failed", reason=str(exc))
                    print(f"[ERROR] Scale reader failed: {exc}")
                    break
                finally:
                    if self._serial and self._serial.is_open:
                        self._serial.close()
                    self._serial = None

                if self._running:
                    self.state = "reconnecting"
                    self._reconnect_count += 1
                    self._stop_event.wait(delay)
                    delay = min(delay * 2, self.reconnect_max_seconds)
        finally:
            self._running = False
            # Preserve a terminal "failed" so the service fail-fast can see it.
            if self.state != "failed":
                self.state = "stopped"
            if self._serial and self._serial.is_open:
                self._serial.close()

    def _mark_stalled(self, reason):
        now = time.monotonic()
        self.last_error = reason
        self.state = "stalled"
        self._data_announced = False
        if self._outage_started_monotonic is None:
            self._outage_started_monotonic = now
            self._last_stall_report_monotonic = now
            self._emit_health("stalled", reason=reason)
        elif now - self._last_stall_report_monotonic >= self.stall_repeat_seconds:
            self._last_stall_report_monotonic = now
            self._emit_health(
                "stalled_ongoing", reason=reason,
                outage_seconds=now - self._outage_started_monotonic,
            )

    def _emit_health(self, event, **details):
        if not self.on_health:
            return
        payload = {
            "event": event,
            "port": self.port,
            "last_valid_age_seconds": (
                None if self._last_valid_monotonic is None
                else max(0.0, time.monotonic() - self._last_valid_monotonic)
            ),
            "last_valid_timestamp": (
                self.latest.timestamp.isoformat(timespec="milliseconds")
                if self.latest is not None else None
            ),
            "reconnect_count": self._reconnect_count,
            **details,
        }
        try:
            self.on_health(event, payload)
        except Exception as exc:
            print(f"[ERROR] Reader health callback failed: {exc}")

    def _run_from_dump_file(self, file_path: str):
        """Giả lập đọc serial bằng dữ liệu dump từ file nhị phân."""
        print(f"[READER] Đang đọc dữ liệu giả lập từ file: {file_path}")

        try:
            with open(file_path, "rb") as f:
                dump_data = f.read()
        except FileNotFoundError:
            print(f"[ERROR] Không tìm thấy file dump: {file_path}")
            return

        if not dump_data:
            print("[ERROR] File dump rỗng, không có dữ liệu để đọc.")
            return

        print(f"[READER] Nạp thành công {len(dump_data)} bytes dữ liệu dump.")

        chunk_size = 64
        while self._running:
            for idx in range(0, len(dump_data), chunk_size):
                if not self._running:
                    break

                raw = dump_data[idx: idx + chunk_size]
                frames = self._parser.feed(raw)
                for frame in frames:
                    self._handle_frame(frame)

                time.sleep(0.02)

    def _get_status(self, frame: WeightFrame) -> str:
        """Determine scale status: OVERLOAD, STABLE, or UNSTABLE."""
        if frame.digits_str == "999999":
            self._reset_stability_history()
            return "OVERLOAD"

        self._recent_weights.append(frame.weight)
        if frame.weight == self._same_weight:
            self._same_weight_count += 1
        else:
            self._same_weight = frame.weight
            self._same_weight_count = 1
        frame.same_weight_count = self._same_weight_count

        if self._same_weight_count >= EXACT_STABLE_COUNT:
            frame.stable_weight = frame.weight
            frame.stability_rule = "exact_5"
            return "STABLE"

        if len(self._recent_weights) >= STABLE_COUNT:
            w_min = min(self._recent_weights)
            w_max = max(self._recent_weights)
            if (w_max - w_min) <= STABLE_TOLERANCE:
                counts = Counter(self._recent_weights)
                highest_count = max(counts.values())
                frame.stable_weight = next(
                    weight
                    for weight in reversed(self._recent_weights)
                    if counts[weight] == highest_count
                )
                frame.stability_rule = "spread_10"
                return "STABLE"

        return "UNSTABLE"

    def _reset_stability_history(self):
        self._recent_weights.clear()
        self._same_weight = None
        self._same_weight_count = 0

    def _handle_frame(self, frame: WeightFrame):
        """Xử lý mỗi frame nhận được."""
        if not frame.checksum_ok:
            self._reset_stability_history()
            self._prev_status = "UNSTABLE"
            return
        frame.status = self._get_status(frame)
        self.latest = frame

        # Fire on every frame for session logic (stable counting etc.)
        if self.on_frame:
            try:
                self.on_frame(frame)
            except Exception as exc:
                print(f"[ERROR] Frame callback failed: {exc}")

        # Detect status transitions — fires on every change
        if frame.status != self._prev_status:
            old_status = self._prev_status
            self._prev_status = frame.status
            if self.on_status_change:
                try:
                    self.on_status_change(frame, old_status, frame.status)
                except Exception as exc:
                    print(f"[ERROR] Status callback failed: {exc}")

        now = time.time()

        # Throttled callback for logging/display (~1s)
        if now - self._last_print >= 1.0:
            if self.on_weight:
                try:
                    self.on_weight(frame)
                except Exception as exc:
                    print(f"[ERROR] Weight callback failed: {exc}")
            self._last_print = now

        # Ghi DB theo interval
        if frame.checksum_ok and (now - self._last_log + 1e-9 >= self.log_interval):
            try:
                self._db.save(frame)
                self._last_log = now
            except Exception as exc:
                print(f"[ERROR] Scale DB save failed: {exc}")


# ─────────────────────────────────────────────
#  DEMO — chạy trực tiếp
# ─────────────────────────────────────────────
def demo_console():
    """Demo đơn giản: in dữ liệu ra console và lưu DB."""

    reader = D2008Reader(
        port=SERIAL_PORT,
        baud=BAUD_RATE,
        db_file=DB_FILE,
        dump_file=SERIAL_DUMP_FILE,
        log_interval=LOG_INTERVAL,
    )

    # Gán callback in ra console
    def on_weight(frame: WeightFrame):
        ck = "OK" if frame.checksum_ok else "FAIL"
        print(f"  {frame.status:<10} {frame.weight:>10.{frame.decimal_pos}f} kg   "
              f"[{frame.timestamp.strftime('%H:%M:%S')}]  cksum:{ck}")

    reader.on_weight = on_weight
    reader.start()

    print("\n=== D2008 Scale Reader ===")
    print(f"Stability: {STABLE_COUNT} readings within {STABLE_TOLERANCE} kg")
    print("Nhấn Ctrl+C để dừng\n")
    print(f"{'Status':<10} {'Weight':>12}     {'Time'}       {'Checksum'}")
    print("-" * 55)

    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        reader.stop()
        print("\n--- 20 bản ghi gần nhất trong DB ---")
        db = ScaleDatabase(DB_FILE)
        for row in db.get_recent(20):
            status = row.get('status', '?')
            print(f"  [{row['timestamp']}]  {row['weight_kg']:>10.3f} kg  {status}")


# ─────────────────────────────────────────────
#  TEST PARSER (không cần cân thật)
# ─────────────────────────────────────────────
def test_parser():
    """
    Test parser với dữ liệu giả lập.
    Theo tài liệu: truyền 20.00 → frame:
      02 2B 30 30 32 30 30 30 32 31 1B 03
    """
    print("=== Test Parser (không cần cân thật) ===\n")

    # Tạo frame test theo đúng tài liệu (giá trị 20.00 kg)
    def make_frame(value_str: str, decimal: int, sign: str = '+') -> bytes:
        """Tạo frame hợp lệ để test."""
        sign_byte = 0x2B if sign == '+' else 0x2D
        digits = value_str.zfill(6).encode('ascii')
        dec_byte = 0x30 + decimal

        payload = bytes([sign_byte]) + digits + bytes([dec_byte])

        # Tính XOR verify
        xor_val = 0
        for b in payload:
            xor_val ^= b
        h = (xor_val >> 4) & 0x0F
        l = xor_val & 0x0F
        encode = lambda n: n + 0x30 if n <= 9 else n + 0x37

        return bytes([0x02]) + payload + bytes([encode(h), encode(l), 0x03])

    parser = D2008Parser()

    tests = [
        ("002000", 2, '+'),   # 20.00 kg
        ("050000", 0, '+'),   # 50000 kg
        ("001500", 3, '+'),   # 1.500 kg
        ("000000", 2, '+'),   # 0.00 kg (zero)
        ("010230", 1, '-'),   # -1023.0 kg (âm)
        ("999999", 0, '+'),   # OVERLOAD
    ]

    for val, dec, sign in tests:
        frame_bytes = make_frame(val, dec, sign)
        frames = parser.feed(frame_bytes)
        if frames:
            f = frames[0]
            print(f"  Input: {val} dec={dec} sign={sign}")
            print(f"  Output: weight={f.weight} | digits={f.digits_str} | checksum={'OK' if f.checksum_ok else 'FAIL'}")
            print()

    print("Test hoàn thành!")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test_parser()
    else:
        demo_console()
