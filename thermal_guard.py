"""Independent hardware-temperature and free-space guard for long runs."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


class ThermalTrip(RuntimeError):
    """Raised when the guard has requested a safe stop."""


@dataclass(frozen=True)
class GuardSettings:
    poll_seconds: float = 5.0
    sustained_seconds: float = 30.0
    # The local RTX A2000 reports target=88 C and max-operating=95 C.
    # Stop above the normal control target while retaining a margin below max.
    gpu_stop_c: float = 90.0
    gpu_critical_c: float = 94.0
    cpu_stop_c: float = 95.0
    cpu_critical_c: float = 100.0
    acpi_stop_c: float = 80.0
    acpi_critical_c: float = 90.0
    minimum_free_gib: float = 20.0
    gpu_failure_limit: int = 6

    def validate(self) -> None:
        if self.poll_seconds <= 0 or self.sustained_seconds < 0:
            raise ValueError("Thermal polling intervals must be non-negative")
        for name, stop, critical in (
            ("GPU", self.gpu_stop_c, self.gpu_critical_c),
            ("CPU", self.cpu_stop_c, self.cpu_critical_c),
            ("ACPI", self.acpi_stop_c, self.acpi_critical_c),
        ):
            if stop <= 0 or critical < stop:
                raise ValueError(f"{name} critical temperature must be >= stop")
        if self.minimum_free_gib < 0:
            raise ValueError("Minimum free space cannot be negative")
        if self.gpu_failure_limit <= 0:
            raise ValueError("GPU sensor failure limit must be positive")


_WINDOWS_SENSOR_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$cpu = @()
foreach ($ns in @('root/LibreHardwareMonitor', 'root/OpenHardwareMonitor')) {
    $sensors = Get-CimInstance -Namespace $ns -ClassName Sensor -ErrorAction SilentlyContinue |
        Where-Object {
            $_.SensorType -eq 'Temperature' -and (
                $_.Identifier -match 'cpu|intelcpu|amdcpu' -or
                $_.Parent -match 'cpu|intelcpu|amdcpu' -or
                $_.Name -match 'CPU Package|Core Max|Tctl|Tdie|CPU Die'
            )
        }
    foreach ($sensor in $sensors) {
        $cpu += [pscustomobject]@{
            name = [string]$sensor.Name
            value_c = [double]$sensor.Value
            provider = [string]$ns
        }
    }
}
[pscustomobject]@{ cpu = @($cpu) } |
    ConvertTo-Json -Compress -Depth 4
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run(command: list[str], timeout: float = 6.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=(
            subprocess.CREATE_NO_WINDOW
            if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW")
            else 0
        ),
    )


class TemperatureGuard:
    """Poll sensors and turn sustained temperature excursions into a stop."""

    def __init__(
        self,
        settings: GuardSettings,
        storage_path: str | os.PathLike,
        log_path: str | os.PathLike | None = None,
    ) -> None:
        settings.validate()
        self.settings = settings
        self.storage_path = Path(storage_path).resolve()
        self.log_path = Path(log_path).resolve() if log_path else None
        self._exceeded_since: dict[str, float] = {}
        self._gpu_failures = 0
        self._last_print = 0.0
        self._nvidia_smi = shutil.which("nvidia-smi")
        self._gpu_limits = self._query_gpu_limits()

    def settings_dict(self) -> dict:
        return asdict(self.settings)

    def reset_sustained_state(self) -> None:
        self._exceeded_since.clear()
        self._gpu_failures = 0

    @staticmethod
    def _temperature_value(element) -> float | None:
        if element is None or not element.text:
            return None
        raw = element.text.strip().removesuffix(" C").strip()
        if not raw or raw.upper() == "N/A":
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    def _query_gpu_limits(self) -> dict[int, dict]:
        """Read manufacturer/firmware thermal limits reported by nvidia-smi."""
        if not self._nvidia_smi:
            return {}
        try:
            result = _run([self._nvidia_smi, "-q", "-x"])
        except (OSError, subprocess.TimeoutExpired):
            return {}
        if result.returncode != 0:
            return {}
        try:
            root = ET.fromstring(result.stdout)
        except ET.ParseError:
            return {}
        limits = {}
        for index, gpu in enumerate(root.findall("gpu")):
            temperature = gpu.find("temperature")
            if temperature is None:
                continue
            limits[index] = {
                "target_temperature_c": self._temperature_value(
                    temperature.find("gpu_target_temperature")
                ),
                "max_operating_temperature_c": self._temperature_value(
                    temperature.find("gpu_temp_max_gpu_threshold")
                ),
                "slowdown_temperature_c": self._temperature_value(
                    temperature.find("gpu_temp_slow_threshold")
                ),
                "shutdown_temperature_c": self._temperature_value(
                    temperature.find("gpu_temp_max_threshold")
                ),
            }
        return limits

    def _gpu_sample(self) -> tuple[list[dict], str | None]:
        if not self._nvidia_smi:
            return [], "nvidia-smi was not found"
        try:
            result = _run([
                self._nvidia_smi,
                "--query-gpu=index,name,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ])
        except (OSError, subprocess.TimeoutExpired) as exc:
            return [], f"nvidia-smi failed: {exc}"
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            return [], f"nvidia-smi exited {result.returncode}: {detail}"
        rows = []
        for row in csv.reader(result.stdout.splitlines()):
            if len(row) < 5:
                continue
            try:
                parsed = {
                    "index": int(row[0].strip()),
                    "name": row[1].strip(),
                    "temperature_c": float(row[2].strip()),
                    "power_w": float(row[3].strip()),
                    "power_limit_w": float(row[4].strip()),
                }
                parsed.update(self._gpu_limits.get(parsed["index"], {}))
                rows.append(parsed)
            except ValueError:
                continue
        if not rows:
            return [], "nvidia-smi returned no parseable GPU temperature"
        return rows, None

    def _windows_sample(self) -> tuple[list[dict], list[dict], str | None]:
        if os.name != "nt":
            return [], [], None
        powershell = shutil.which("powershell.exe") or shutil.which("powershell")
        if not powershell:
            return [], [], "PowerShell was not found"
        try:
            result = _run(
                [powershell, "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_SENSOR_SCRIPT],
                timeout=8.0,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return [], [], f"Windows temperature query failed: {exc}"
        if result.returncode != 0 or not result.stdout.strip():
            detail = result.stderr.strip() or result.stdout.strip()
            return [], [], f"Windows temperature query failed: {detail}"
        try:
            payload = json.loads(result.stdout.strip())
        except json.JSONDecodeError as exc:
            return [], [], f"Windows temperature JSON was invalid: {exc}"
        zones, zone_error = self._acpi_sample()
        cpu_payload = payload.get("cpu") or []
        if isinstance(cpu_payload, dict):
            cpu_payload = [cpu_payload]
        return list(cpu_payload), zones, zone_error

    def _acpi_sample(self) -> tuple[list[dict], str | None]:
        typeperf = shutil.which("typeperf.exe") or shutil.which("typeperf")
        if not typeperf:
            return [], "typeperf was not found"
        try:
            result = _run([
                typeperf,
                r"\Thermal Zone Information(*)\Temperature",
                "-sc",
                "1",
            ])
        except (OSError, subprocess.TimeoutExpired) as exc:
            return [], f"ACPI temperature query failed: {exc}"
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            return [], f"ACPI temperature query failed: {detail}"
        rows = [
            row for row in csv.reader(result.stdout.splitlines())
            if len(row) >= 2
        ]
        if len(rows) < 2:
            return [], "ACPI temperature query returned no samples"
        headers = rows[0]
        for values in rows[1:]:
            if len(values) != len(headers):
                continue
            zones = []
            try:
                for index in range(1, len(values)):
                    zones.append({
                        "name": headers[index],
                        "value_c": float(values[index]) - 273.15,
                        "provider": "Windows ACPI thermal zone",
                    })
            except ValueError:
                continue
            if zones:
                return zones, None
        return [], "ACPI temperature query returned no parseable samples"

    def sample(
        self,
        *,
        phase: str,
        condition: str | None,
        child_pid: int | None,
    ) -> dict:
        gpus, gpu_error = self._gpu_sample()
        cpu, zones, windows_error = self._windows_sample()
        free_gib = shutil.disk_usage(self.storage_path).free / (1024 ** 3)
        record = {
            "timestamp_utc": _utc_now(),
            "phase": phase,
            "condition": condition,
            "child_pid": child_pid,
            "gpus": gpus,
            "cpu_sensors": cpu,
            "acpi_thermal_zones": zones,
            "free_gib": free_gib,
            "gpu_error": gpu_error,
            "windows_sensor_error": windows_error,
        }
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
        return record

    def assert_ready(self, record: dict) -> None:
        if not record["gpus"]:
            raise RuntimeError(
                "GPU temperature monitoring is unavailable: "
                + str(record.get("gpu_error") or "unknown sensor error")
            )
        for gpu in record["gpus"]:
            maximum = gpu.get("max_operating_temperature_c")
            target = gpu.get("target_temperature_c")
            if maximum is not None and self.settings.gpu_critical_c >= maximum:
                raise RuntimeError(
                    "GPU critical threshold must remain below the reported "
                    f"maximum operating temperature: {self.settings.gpu_critical_c:.1f} C "
                    f">= {float(maximum):.1f} C"
                )
            if target is not None and self.settings.gpu_stop_c <= target:
                raise RuntimeError(
                    "GPU sustained-stop threshold is at/below the GPU's normal "
                    f"target temperature: {self.settings.gpu_stop_c:.1f} C "
                    f"<= {float(target):.1f} C"
                )
        if record["free_gib"] < self.settings.minimum_free_gib:
            raise RuntimeError(
                f"Free space is already below the safety reserve: "
                f"{record['free_gib']:.1f} GiB < {self.settings.minimum_free_gib:.1f} GiB"
            )

    def _temperature_reason(
        self,
        key: str,
        label: str,
        value: float | None,
        stop: float,
        critical: float,
        now: float,
    ) -> str | None:
        if value is None:
            self._exceeded_since.pop(key, None)
            return None
        if value >= critical:
            return f"{label} reached critical temperature {value:.1f} C"
        if value < stop:
            self._exceeded_since.pop(key, None)
            return None
        started = self._exceeded_since.setdefault(key, now)
        elapsed = now - started
        if elapsed >= self.settings.sustained_seconds:
            return (
                f"{label} stayed at or above {stop:.1f} C for "
                f"{elapsed:.0f} seconds (current {value:.1f} C)"
            )
        return None

    def evaluate(self, record: dict, now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else float(now)
        if record["gpus"]:
            self._gpu_failures = 0
        else:
            self._gpu_failures += 1
            if self._gpu_failures >= self.settings.gpu_failure_limit:
                return (
                    "GPU temperature sensor failed "
                    f"{self._gpu_failures} consecutive times"
                )
        if record["free_gib"] < self.settings.minimum_free_gib:
            return (
                f"Free space fell below {self.settings.minimum_free_gib:.1f} GiB "
                f"(current {record['free_gib']:.1f} GiB)"
            )

        maximums = {
            "gpu": max(
                (float(item["temperature_c"]) for item in record["gpus"]),
                default=None,
            ),
            "cpu": max(
                (float(item["value_c"]) for item in record["cpu_sensors"]),
                default=None,
            ),
            "acpi": max(
                (float(item["value_c"]) for item in record["acpi_thermal_zones"]),
                default=None,
            ),
        }
        for arguments in (
            (
                "gpu",
                "GPU",
                maximums["gpu"],
                self.settings.gpu_stop_c,
                self.settings.gpu_critical_c,
            ),
            (
                "cpu",
                "CPU Package",
                maximums["cpu"],
                self.settings.cpu_stop_c,
                self.settings.cpu_critical_c,
            ),
            (
                "acpi",
                "ACPI thermal zone",
                maximums["acpi"],
                self.settings.acpi_stop_c,
                self.settings.acpi_critical_c,
            ),
        ):
            reason = self._temperature_reason(*arguments, now)
            if reason:
                return reason
        return None

    def summary(self, record: dict) -> str:
        gpu = max(
            (float(item["temperature_c"]) for item in record["gpus"]),
            default=None,
        )
        cpu = max(
            (float(item["value_c"]) for item in record["cpu_sensors"]),
            default=None,
        )
        acpi = max(
            (float(item["value_c"]) for item in record["acpi_thermal_zones"]),
            default=None,
        )
        targets = [
            float(item["target_temperature_c"])
            for item in record["gpus"]
            if item.get("target_temperature_c") is not None
        ]
        operating_maxima = [
            float(item["max_operating_temperature_c"])
            for item in record["gpus"]
            if item.get("max_operating_temperature_c") is not None
        ]
        gpu_limits = ""
        if targets or operating_maxima:
            target_text = f"/target{min(targets):.0f}" if targets else ""
            maximum_text = f"/max{min(operating_maxima):.0f}" if operating_maxima else ""
            gpu_limits = target_text + maximum_text
        return (
            f"GPU={gpu:.0f}C{gpu_limits}" if gpu is not None else "GPU=N/A"
        ) + (
            f", CPU={cpu:.0f}C" if cpu is not None else ", CPU=N/A"
        ) + (
            f", ACPI={acpi:.0f}C" if acpi is not None else ", ACPI=N/A"
        ) + f", free={record['free_gib']:.1f}GiB"
