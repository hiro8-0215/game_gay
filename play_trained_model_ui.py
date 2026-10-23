"""Polished click/tap desktop UI for playing saved fixed-protocol models."""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk


MESSAGE_PREFIX = "@@AZ_UI@@"
SUPPORTED_PROTOCOLS = {"fixed-v4", "mancala-v1"}
GAME_ORDER = {"othello": 0, "hex": 1, "connect4": 2, "mancala": 3}
GAME_LABELS = {
    "othello": "Othello",
    "hex": "Hex",
    "connect4": "Connect Four",
    "mancala": "Mancala (Kalah)",
}

BG = "#0b1220"
PANEL = "#111b2e"
PANEL_2 = "#17233a"
TEXT = "#edf3ff"
MUTED = "#8fa3bf"
TEAL = "#2dd4bf"
TEAL_DARK = "#0f766e"
ORANGE = "#fb923c"
ORANGE_DARK = "#9a3412"
BLUE = "#3b82f6"
RED = "#fb7185"
GRID = "#334155"


@dataclass(frozen=True)
class CheckpointOption:
    label: str
    filename: str
    generation: int


@dataclass(frozen=True)
class ModelEntry:
    run_dir: Path
    game: str
    size: int
    seed: int
    protocol_version: str
    implementation_version: str
    checkpoints: tuple[CheckpointOption, ...]

    @property
    def game_label(self) -> str:
        return GAME_LABELS[self.game]

    @property
    def board_label(self) -> str:
        if self.game == "connect4":
            return "7×6"
        if self.game == "mancala":
            return f"{self.size}穴・各4石"
        return f"{self.size}×{self.size}"

    @property
    def label(self) -> str:
        latest = max(option.generation for option in self.checkpoints)
        return (
            f"{self.board_label}  ·  seed {self.seed}  ·  "
            f"{self.protocol_version}/{self.implementation_version}  ·  第{latest}世代"
        )


def _latest_metric_generation(run_dir: Path) -> int:
    latest = 0
    metrics = run_dir / "metrics.jsonl"
    if metrics.is_file():
        try:
            with metrics.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        latest = max(latest, int(json.loads(line)["iteration"]))
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass
    return latest


def scan_models(experiments_dir: Path, include_untrained: bool = False) -> list[ModelEntry]:
    entries: list[ModelEntry] = []
    if not experiments_dir.is_dir():
        return entries
    checkpoint_pattern = re.compile(r"checkpoint_(\d+)\.pth\.tar$")
    for run_dir in experiments_dir.iterdir():
        if not run_dir.is_dir():
            continue
        manifest_path = run_dir / "run_config.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            protocol = manifest["protocol"]
            game = str(protocol["game"]).lower()
            size = int(protocol["size"])
            seed = int(protocol["seed"])
            protocol_version = str(protocol.get("protocol_version", "unknown"))
            implementation = str(protocol.get("implementation_version", "unknown"))
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if game not in GAME_LABELS or protocol_version not in SUPPORTED_PROTOCOLS:
            continue

        numbered: dict[int, CheckpointOption] = {}
        for path in run_dir.glob("checkpoint_*.pth.tar"):
            match = checkpoint_pattern.fullmatch(path.name)
            if match:
                generation = int(match.group(1))
                numbered[generation] = CheckpointOption(
                    label=f"第{generation}世代",
                    filename=path.name,
                    generation=generation,
                )
        if not numbered and not include_untrained:
            continue
        latest_metric = _latest_metric_generation(run_dir)
        options = list(numbered.values())
        best = run_dir / "best.pth.tar"
        if best.is_file() and latest_metric > max(numbered, default=0):
            options.append(CheckpointOption(
                label=f"最新モデル・第{latest_metric}世代",
                filename=best.name,
                generation=latest_metric,
            ))
        options.sort(key=lambda item: item.generation, reverse=True)
        entries.append(ModelEntry(
            run_dir=run_dir.resolve(),
            game=game,
            size=size,
            seed=seed,
            protocol_version=protocol_version,
            implementation_version=implementation,
            checkpoints=tuple(options),
        ))
    entries.sort(key=lambda item: (
        GAME_ORDER[item.game], item.size, item.seed, item.implementation_version
    ))
    return entries


def _rounded_rectangle(canvas: tk.Canvas, x1, y1, x2, y2, radius=18, **kwargs):
    radius = min(radius, (x2 - x1) / 2, (y2 - y1) / 2)
    points = [
        x1 + radius, y1, x2 - radius, y1, x2, y1,
        x2, y1 + radius, x2, y2 - radius, x2, y2,
        x2 - radius, y2, x1 + radius, y2, x1, y2,
        x1, y2 - radius, x1, y1 + radius, x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, splinesteps=24, **kwargs)


class ArenaUI:
    def __init__(self, root: tk.Tk, base_dir: Path, smoke_test: bool = False,
                 friends_mode: bool = False):
        self.root = root
        self.base_dir = base_dir
        self.experiments_dir = base_dir / "experiments"
        self.worker_script = base_dir / "play_trained_model_worker.py"
        self.models = scan_models(self.experiments_dir)
        self.all_runs = scan_models(self.experiments_dir, include_untrained=True)
        self.current_models: list[ModelEntry] = []
        self.selected_model: ModelEntry | None = None
        self.checkpoint_lookup: dict[str, CheckpointOption] = {}
        self.worker: subprocess.Popen | None = None
        self.messages: queue.Queue = queue.Queue()
        self.state: dict | None = None
        self.loading = False
        self.thinking = False
        self._resize_after = None
        self._closing = False
        self.friends_mode = friends_mode

        self.root.title("AlphaZero Arena — 対戦")
        self.root.geometry("1240x820")
        self.root.minsize(980, 680)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._configure_style()
        self._build_layout()
        self._on_mode_changed()
        self.root.after(40, self._poll_messages)
        if smoke_test:
            self.root.withdraw()
            self.root.after(300, self.close)

    def _configure_style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground=PANEL_2, background=PANEL_2,
                        foreground=TEXT, arrowcolor=TEXT, bordercolor=GRID,
                        lightcolor=GRID, darkcolor=GRID, padding=8)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL_2)],
                  foreground=[("readonly", TEXT)],
                  selectbackground=[("readonly", PANEL_2)],
                  selectforeground=[("readonly", TEXT)])
        style.configure("Arena.Horizontal.TProgressbar", troughcolor=PANEL_2,
                        background=TEAL, lightcolor=TEAL, darkcolor=TEAL,
                        bordercolor=PANEL_2)

    def _build_layout(self):
        self.root.grid_columnconfigure(0, minsize=352)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        sidebar = tk.Frame(self.root, bg=PANEL, padx=24, pady=22)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_columnconfigure(0, weight=1)

        tk.Label(sidebar, text="ALPHAZERO", bg=PANEL, fg=TEAL,
                 font=("Segoe UI Semibold", 10)).grid(row=0, column=0, sticky="w")
        tk.Label(sidebar, text="対戦アリーナ", bg=PANEL, fg=TEXT,
                 font=("Segoe UI Semibold", 25)).grid(row=1, column=0, sticky="w", pady=(2, 2))
        tk.Label(sidebar, text="盤面を直接クリックして対局",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 10)).grid(
                     row=2, column=0, sticky="w", pady=(0, 22))

        self.mode_var = tk.StringVar(value=(
            "友達と対戦（2人）" if self.friends_mode else "AIと対戦"
        ))
        self.game_var = tk.StringVar()
        self.run_var = tk.StringVar()
        self.checkpoint_var = tk.StringVar()
        self.side_var = tk.StringVar(value="後手")
        self.sims_var = tk.StringVar(value="200")
        row = 3
        self.mode_combo = self._field(sidebar, row, "対戦方法", self.mode_var)
        self.mode_combo["values"] = ("AIと対戦", "友達と対戦（2人）")
        self.mode_combo.bind("<<ComboboxSelected>>", self._on_mode_changed)
        row += 2
        self.game_combo = self._field(sidebar, row, "ゲーム", self.game_var)
        self.game_combo.bind("<<ComboboxSelected>>", self._on_game_changed)
        row += 2
        self.run_combo = self._field(sidebar, row, "盤面・学習条件", self.run_var)
        self.run_combo.bind("<<ComboboxSelected>>", self._on_run_changed)
        row += 2
        self.checkpoint_combo = self._field(sidebar, row, "対戦モデル", self.checkpoint_var)
        row += 2

        selectors = tk.Frame(sidebar, bg=PANEL)
        selectors.grid(row=row, column=0, sticky="ew", pady=(0, 16))
        selectors.grid_columnconfigure((0, 1), weight=1)
        self.side_combo = self._small_field(selectors, 0, "あなた", self.side_var,
                                            ("先手", "後手"))
        self.sims_combo = self._small_field(selectors, 1, "AI探索回数", self.sims_var,
                                            ("25", "50", "100", "200"))
        row += 1

        self.start_button = tk.Button(
            sidebar, text="このモデルと対戦", command=self.start_match,
            bg=TEAL, fg="#062b28", activebackground="#5eead4",
            activeforeground="#062b28", relief="flat", bd=0,
            font=("Segoe UI Semibold", 12), cursor="hand2", pady=12,
        )
        self.start_button.grid(row=row, column=0, sticky="ew", pady=(2, 12))
        row += 1

        controls = tk.Frame(sidebar, bg=PANEL)
        controls.grid(row=row, column=0, sticky="ew")
        controls.grid_columnconfigure((0, 1), weight=1)
        self.reset_button = self._secondary_button(controls, "最初から", self.reset_match)
        self.reset_button.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        self.undo_button = self._secondary_button(controls, "一手戻す", self.undo_move)
        self.undo_button.grid(row=0, column=1, sticky="ew", padx=(5, 0))
        row += 1

        self.progress = ttk.Progressbar(
            sidebar, mode="indeterminate", style="Arena.Horizontal.TProgressbar"
        )
        self.progress.grid(row=row, column=0, sticky="ew", pady=(18, 8))
        row += 1
        self.status_var = tk.StringVar(value="モデルを選んで対局を開始してください")
        self.status_label = tk.Label(
            sidebar, textvariable=self.status_var, bg=PANEL_2, fg=TEXT,
            font=("Segoe UI", 10), justify="left", anchor="w",
            wraplength=285, padx=14, pady=12,
        )
        self.status_label.grid(row=row, column=0, sticky="ew")
        row += 1

        self.device_var = tk.StringVar(value="")
        tk.Label(sidebar, textvariable=self.device_var, bg=PANEL, fg=MUTED,
                 font=("Cascadia Mono", 8), justify="left", anchor="w",
                 wraplength=290).grid(row=row, column=0, sticky="ew", pady=(10, 0))
        sidebar.grid_rowconfigure(row + 1, weight=1)

        main = tk.Frame(self.root, bg=BG, padx=24, pady=20)
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)

        header = tk.Frame(main, bg=BG)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        header.grid_columnconfigure(0, weight=1)
        self.match_title = tk.StringVar(value="対局待機中")
        self.turn_var = tk.StringVar(value="")
        tk.Label(header, textvariable=self.match_title, bg=BG, fg=TEXT,
                 font=("Segoe UI Semibold", 18)).grid(row=0, column=0, sticky="w")
        tk.Label(header, textvariable=self.turn_var, bg=BG, fg=TEAL,
                 font=("Segoe UI Semibold", 11)).grid(row=0, column=1, sticky="e")

        canvas_frame = tk.Frame(main, bg=PANEL, highlightthickness=1,
                                highlightbackground="#22304a")
        canvas_frame.grid(row=1, column=0, sticky="nsew")
        canvas_frame.grid_columnconfigure(0, weight=1)
        canvas_frame.grid_rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(canvas_frame, bg=PANEL, bd=0, highlightthickness=0,
                                cursor="arrow")
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=3, pady=3)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        self.move_var = tk.StringVar(value="盤面の合法手は色付きで表示されます")
        tk.Label(main, textvariable=self.move_var, bg=BG, fg=MUTED,
                 font=("Segoe UI", 10)).grid(row=2, column=0, sticky="w", pady=(10, 0))

    def _field(self, parent, row, label, variable):
        field_label = tk.Label(parent, text=label, bg=PANEL, fg=MUTED,
                               font=("Segoe UI Semibold", 9))
        field_label.grid(row=row, column=0, sticky="w")
        combo = ttk.Combobox(parent, textvariable=variable, state="readonly",
                             font=("Segoe UI", 10))
        combo.grid(row=row + 1, column=0, sticky="ew", pady=(5, 14))
        combo.field_label = field_label
        return combo

    def _small_field(self, parent, column, label, variable, values):
        frame = tk.Frame(parent, bg=PANEL)
        frame.grid(row=0, column=column, sticky="ew", padx=(0, 5) if column == 0 else (5, 0))
        tk.Label(frame, text=label, bg=PANEL, fg=MUTED,
                 font=("Segoe UI Semibold", 9)).pack(anchor="w")
        combo = ttk.Combobox(frame, textvariable=variable, values=values,
                             state="readonly", font=("Segoe UI", 10), width=9)
        combo.pack(fill="x", pady=(5, 0))
        return combo

    def _secondary_button(self, parent, text, command):
        return tk.Button(parent, text=text, command=command, bg=PANEL_2, fg=TEXT,
                         activebackground="#22324f", activeforeground=TEXT,
                         relief="flat", bd=0, font=("Segoe UI Semibold", 10),
                         cursor="hand2", pady=9)

    def _is_friends_mode(self) -> bool:
        return self.mode_var.get() == "友達と対戦（2人）"

    def _on_mode_changed(self, _event=None):
        friends = self._is_friends_mode()
        for widget in (self.checkpoint_combo.field_label, self.checkpoint_combo,
                       self.side_combo.master, self.sims_combo.master):
            widget.grid_remove() if friends else widget.grid()
        self.run_combo.field_label.configure(
            text="盤面・ルール" if friends else "盤面・学習条件"
        )
        self.start_button.configure(
            text="友達と対戦を始める" if friends else "このモデルと対戦"
        )
        self._populate_games()

    def _populate_games(self):
        available = []
        runs = self.all_runs if self._is_friends_mode() else self.models
        for game in sorted({model.game for model in runs}, key=GAME_ORDER.get):
            available.append(GAME_LABELS[game])
        self.game_combo["values"] = available
        if not available:
            self.start_button.configure(state="disabled")
            self.status_var.set("対局できるゲーム設定が見つかりません")
            self._draw_empty("ゲーム設定がありません")
            return
        preferred = self.game_var.get() if self.game_var.get() in available else (
            "Othello" if "Othello" in available else available[0]
        )
        self.game_var.set(preferred)
        self._on_game_changed()
        if self.state is None:
            self._draw_empty("ゲームと盤面を選んで対戦を始めてください")

    def _on_game_changed(self, _event=None):
        reverse = {label: game for game, label in GAME_LABELS.items()}
        selected_game = reverse.get(self.game_var.get())
        runs = self.all_runs if self._is_friends_mode() else self.models
        candidates = [m for m in runs if m.game == selected_game]
        if self._is_friends_mode():
            by_size = {}
            for model in candidates:
                by_size.setdefault(model.size, model)
            self.current_models = list(by_size.values())
        else:
            self.current_models = candidates
        labels = [model.board_label if self._is_friends_mode() else model.label
                  for model in self.current_models]
        self.run_combo["values"] = labels
        if labels:
            self.run_var.set(labels[-1] if selected_game == "othello" else labels[0])
            self._on_run_changed()

    def _on_run_changed(self, _event=None):
        self.selected_model = next(
            (model for model in self.current_models if (
                model.board_label if self._is_friends_mode() else model.label
            ) == self.run_var.get()),
            None,
        )
        if self.selected_model is None:
            return
        self.checkpoint_lookup = {
            option.label: option for option in self.selected_model.checkpoints
        }
        values = list(self.checkpoint_lookup)
        self.checkpoint_combo["values"] = values
        if values:
            self.checkpoint_var.set(values[0])

    def start_match(self):
        model = self.selected_model
        checkpoint = self.checkpoint_lookup.get(self.checkpoint_var.get())
        friends = self._is_friends_mode()
        if model is None or (not friends and checkpoint is None):
            messagebox.showwarning("条件未選択", "ゲームと対戦条件を選択してください")
            return
        self._stop_worker()
        command = [
            sys.executable, "-u", str(self.worker_script),
            "--run-dir", str(model.run_dir),
            "--mode", "human-human" if friends else "human-ai",
        ]
        if not friends:
            command.extend([
                "--checkpoint", checkpoint.filename,
                "--human-player", str(1 if self.side_var.get() == "先手" else -1),
                "--simulations", self.sims_var.get(),
            ])
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            self.worker = subprocess.Popen(
                command, cwd=self.base_dir, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=flags,
            )
        except Exception as exc:
            messagebox.showerror("起動エラー", str(exc))
            return
        self.state = None
        self.loading = True
        self.thinking = False
        self._set_busy(True, "対局を準備しています…" if friends else "モデルをGPUへ読み込んでいます…")
        self.match_title.set(
            f"{model.game_label} {model.board_label}  ·  "
            + ("友達と対戦" if friends else checkpoint.label)
        )
        threading.Thread(target=self._read_stdout, args=(self.worker,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self.worker,), daemon=True).start()

    def _read_stdout(self, worker):
        try:
            for line in worker.stdout:
                line = line.strip()
                if not line.startswith(MESSAGE_PREFIX):
                    if line:
                        self.messages.put({"type": "log", "message": line})
                    continue
                try:
                    self.messages.put(json.loads(line[len(MESSAGE_PREFIX):]))
                except json.JSONDecodeError:
                    self.messages.put({"type": "log", "message": line})
        finally:
            self.messages.put({"type": "worker_exit", "code": worker.poll()})

    def _read_stderr(self, worker):
        for line in worker.stderr:
            if line.strip():
                self.messages.put({"type": "log", "message": line.strip()})

    def _poll_messages(self):
        if self._closing:
            return
        try:
            while True:
                self._handle_message(self.messages.get_nowait())
        except queue.Empty:
            pass
        self.root.after(40, self._poll_messages)

    def _handle_message(self, message: dict):
        kind = message.get("type")
        if kind == "ready":
            self.loading = False
            self.device_var.set(
                f"device: {message.get('device')}\n{message.get('run_name')}\n"
                f"{message.get('checkpoint')}"
            )
            self._set_busy(False)
            self._update_state(message["state"])
        elif kind == "state":
            self.thinking = False
            self._set_busy(False)
            self._update_state(message["state"])
        elif kind == "thinking":
            self.thinking = True
            self._set_busy(True, f"AIが{message.get('simulations')}回探索しています…")
        elif kind == "ai_move":
            pass
        elif kind in {"error", "fatal"}:
            self.loading = False
            self.thinking = False
            self._set_busy(False)
            self.status_var.set(message.get("message", "不明なエラー"))
            if message.get("state"):
                self._update_state(message["state"])
            if kind == "fatal":
                messagebox.showerror("対局エンジンエラー", message.get("message", ""))
        elif kind == "worker_exit":
            if not self._closing and self.worker is not None and message.get("code") not in (None, 0):
                self.status_var.set("対局エンジンが終了しました。設定を確認してください")
        elif kind == "log":
            # Keep the clean UI focused; the VS Code terminal still receives
            # fatal details through the worker message when necessary.
            pass

    def _set_busy(self, busy: bool, text: str | None = None):
        if busy:
            self.progress.start(12)
            self.start_button.configure(state="disabled")
            if text:
                self.status_var.set(text)
        else:
            self.progress.stop()
            self.start_button.configure(state="normal")

    def _update_state(self, state: dict):
        self.state = state
        turn = state.get("turn")
        if state.get("terminal"):
            outcome = state.get("outcome")
            result = {
                "human_win": "あなたの勝ち", "ai_win": "AIの勝ち",
                "first_win": "先手の勝ち", "second_win": "後手の勝ち",
                "draw": "引き分け",
            }.get(outcome, "対局終了")
            self.turn_var.set(result)
            self.status_var.set(f"{result}です。もう一局または一手戻すを選べます")
        elif turn == "human":
            self.turn_var.set(
                ("先手の手番" if state["current_player"] == 1 else "後手の手番")
                if state.get("mode") == "human-human" else "あなたの手番"
            )
            self.status_var.set(state.get("notice") or "色付きの合法手をクリックしてください")
        else:
            self.turn_var.set("AIの手番")
            if not self.thinking:
                self.status_var.set(state.get("notice") or "AIが考えています")
        scores = state.get("scores", {})
        details = ("2人対戦" if state.get("mode") == "human-human"
                   else f"MCTS {state.get('simulations')}回")
        self.move_var.set(
            f"{state.get('move_count', 0)}手目  ·  先手 {scores.get('first', 0)}  —  "
            f"後手 {scores.get('second', 0)}  ·  {details}"
        )
        self.undo_button.configure(state="normal" if state.get("can_undo") else "disabled")
        self.draw_board()

    def _send(self, payload: dict):
        if self.worker is None or self.worker.poll() is not None or self.worker.stdin is None:
            return
        try:
            self.worker.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.worker.stdin.flush()
        except (BrokenPipeError, OSError):
            self.status_var.set("対局エンジンとの接続が切れました")

    def play_action(self, action: int):
        if not self.state or self.loading or self.thinking:
            return
        if self.state.get("turn") != "human" or action not in self.state.get("valid_actions", []):
            return
        self._set_busy(True, "着手を反映しています…")
        self._send({"command": "move", "action": int(action)})

    def reset_match(self):
        if self.worker is None or self.worker.poll() is not None:
            return
        self._send({"command": "reset"})

    def undo_move(self):
        if self.worker is None or self.worker.poll() is not None or self.thinking:
            return
        self._send({"command": "undo"})

    def _stop_worker(self):
        worker = self.worker
        self.worker = None
        if worker is None:
            return
        try:
            if worker.poll() is None and worker.stdin:
                worker.stdin.write(json.dumps({"command": "quit"}) + "\n")
                worker.stdin.flush()
                worker.wait(timeout=2)
        except Exception:
            if worker.poll() is None:
                worker.terminate()

    def close(self):
        self._closing = True
        self._stop_worker()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _on_canvas_resize(self, _event=None):
        if self._resize_after is not None:
            self.root.after_cancel(self._resize_after)
        self._resize_after = self.root.after(60, self.draw_board)

    def _draw_empty(self, text):
        self.canvas.delete("all")
        width = max(400, self.canvas.winfo_width())
        height = max(400, self.canvas.winfo_height())
        self.canvas.create_text(width / 2, height / 2 - 18, text="◈", fill=TEAL,
                                font=("Segoe UI Symbol", 42))
        self.canvas.create_text(width / 2, height / 2 + 38, text=text, fill=MUTED,
                                font=("Segoe UI", 12), width=520, justify="center")

    def draw_board(self):
        self._resize_after = None
        if not self.state:
            return
        self.canvas.delete("all")
        game = self.state["game"]
        if game == "othello":
            self._draw_othello()
        elif game == "hex":
            self._draw_hex()
        elif game == "connect4":
            self._draw_connect4()
        else:
            self._draw_mancala()

    def _interactive(self, action: int) -> bool:
        return bool(
            self.state
            and self.state.get("turn") == "human"
            and not self.thinking
            and action in self.state.get("valid_actions", [])
        )

    def _bind_action(self, tag: str, action: int, normal: str, hover: str):
        if not self._interactive(action):
            return
        self.canvas.tag_bind(tag, "<Button-1>", lambda _e, a=action: self.play_action(a))
        self.canvas.tag_bind(tag, "<Enter>", lambda _e, t=tag: (
            self.canvas.configure(cursor="hand2"), self.canvas.itemconfigure(t, fill=hover)
        ))
        self.canvas.tag_bind(tag, "<Leave>", lambda _e, t=tag: (
            self.canvas.configure(cursor="arrow"), self.canvas.itemconfigure(t, fill=normal)
        ))

    def _draw_othello(self):
        board = self.state["board"]
        n = self.state["size"]
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        side = min(width - 130, height - 115)
        cell = side / n
        x0, y0 = (width - side) / 2, (height - side) / 2 + 8
        _rounded_rectangle(self.canvas, x0 - 18, y0 - 18, x0 + side + 18,
                           y0 + side + 18, radius=24, fill="#075a48", outline="")
        for index in range(n + 1):
            pos = x0 + index * cell
            self.canvas.create_line(pos, y0, pos, y0 + side, fill="#0b8a70", width=1)
            pos_y = y0 + index * cell
            self.canvas.create_line(x0, pos_y, x0 + side, pos_y, fill="#0b8a70", width=1)
        valid = set(self.state.get("valid_actions", []))
        last = self.state.get("last_action")
        for row in range(n):
            for col in range(n):
                action = row * n + col
                left, top = x0 + col * cell, y0 + row * cell
                if action == last:
                    self.canvas.create_rectangle(left + 2, top + 2, left + cell - 2,
                                                 top + cell - 2, outline="#fde68a", width=3)
                piece = int(board[row][col])
                if piece:
                    pad = cell * 0.13
                    self.canvas.create_oval(left + pad + 3, top + pad + 5,
                                            left + cell - pad + 3, top + cell - pad + 5,
                                            fill="#043c32", outline="")
                    fill = "#111827" if piece == 1 else "#f8fafc"
                    outline = "#020617" if piece == 1 else "#cbd5e1"
                    self.canvas.create_oval(left + pad, top + pad, left + cell - pad,
                                            top + cell - pad, fill=fill, outline=outline, width=2)
                elif action in valid:
                    radius = max(6, cell * 0.12)
                    tag = f"action_{action}"
                    normal = "#5eead4" if self._interactive(action) else "#4b867d"
                    self.canvas.create_oval(left + cell / 2 - radius, top + cell / 2 - radius,
                                            left + cell / 2 + radius, top + cell / 2 + radius,
                                            fill=normal, outline="", tags=(tag,))
                    self._bind_action(tag, action, normal, "#ccfbf1")
        for index in range(n):
            self.canvas.create_text(x0 + (index + .5) * cell, y0 - 31,
                                    text=chr(65 + index), fill=MUTED,
                                    font=("Segoe UI Semibold", 9))
            self.canvas.create_text(x0 - 31, y0 + (index + .5) * cell,
                                    text=str(index + 1), fill=MUTED,
                                    font=("Segoe UI Semibold", 9))

    def _draw_hex(self):
        board = self.state["board"]
        n = self.state["size"]
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        root3 = math.sqrt(3)
        radius = min(
            (width - 170) / (root3 * (n + (n - 1) / 2 + 0.2)),
            (height - 150) / (1.5 * (n - 1) + 2.0),
        )
        radius = max(22, min(radius, 64))
        board_width = root3 * radius * (n + (n - 1) / 2)
        board_height = radius * (1.5 * (n - 1) + 2)
        x0 = (width - board_width) / 2 + root3 * radius / 2
        y0 = (height - board_height) / 2 + radius + 8
        centers = {}
        for row in range(n):
            for col in range(n):
                centers[(row, col)] = (
                    x0 + root3 * radius * (col + row / 2),
                    y0 + 1.5 * radius * row,
                )
        top_left = centers[(0, 0)]
        top_right = centers[(0, n - 1)]
        bottom_left = centers[(n - 1, 0)]
        bottom_right = centers[(n - 1, n - 1)]
        self.canvas.create_line(top_left[0] - radius, top_left[1] - radius,
                                top_right[0] + radius, top_right[1] - radius,
                                fill=TEAL, width=6, capstyle="round")
        self.canvas.create_line(bottom_left[0] - radius, bottom_left[1] + radius,
                                bottom_right[0] + radius, bottom_right[1] + radius,
                                fill=TEAL, width=6, capstyle="round")
        self.canvas.create_line(top_left[0] - radius, top_left[1] - radius / 2,
                                bottom_left[0] - radius, bottom_left[1] + radius / 2,
                                fill=ORANGE, width=6, capstyle="round")
        self.canvas.create_line(top_right[0] + radius, top_right[1] - radius / 2,
                                bottom_right[0] + radius, bottom_right[1] + radius / 2,
                                fill=ORANGE, width=6, capstyle="round")
        valid = set(self.state.get("valid_actions", []))
        last = self.state.get("last_action")
        for row in range(n):
            for col in range(n):
                action = row * n + col
                cx, cy = centers[(row, col)]
                points = []
                for degree in (30, 90, 150, 210, 270, 330):
                    angle = math.radians(degree)
                    points.extend((cx + radius * .91 * math.cos(angle),
                                   cy + radius * .91 * math.sin(angle)))
                piece = int(board[row][col])
                if piece == 1:
                    fill, outline = TEAL_DARK, TEAL
                elif piece == -1:
                    fill, outline = ORANGE_DARK, ORANGE
                elif action in valid and self._interactive(action):
                    fill, outline = "#1f4250", TEAL
                else:
                    fill, outline = "#243149", "#45546d"
                if action == last:
                    outline = "#fde68a"
                tag = f"action_{action}"
                self.canvas.create_polygon(points, fill=fill, outline=outline,
                                           width=3 if action == last else 2, tags=(tag,))
                self._bind_action(tag, action, fill, "#2d5d68")
                if piece:
                    self.canvas.create_oval(cx - radius * .25, cy - radius * .25,
                                            cx + radius * .25, cy + radius * .25,
                                            fill=TEAL if piece == 1 else ORANGE, outline="")
        self.canvas.create_text(width / 2, y0 - radius * 1.75, text="先手：上 ↕ 下を接続",
                                fill=TEAL, font=("Segoe UI Semibold", 10))
        self.canvas.create_text(width / 2, y0 + 1.5 * radius * (n - 1) + radius * 1.75,
                                text="後手：左 ↔ 右を接続", fill=ORANGE,
                                font=("Segoe UI Semibold", 10))

    def _draw_connect4(self):
        board = self.state["board"]
        rows, cols = 6, 7
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        cell = min((width - 150) / cols, (height - 150) / rows)
        board_w, board_h = cell * cols, cell * rows
        x0, y0 = (width - board_w) / 2, (height - board_h) / 2 + 25
        _rounded_rectangle(self.canvas, x0 - 18, y0 - 18, x0 + board_w + 18,
                           y0 + board_h + 18, radius=28, fill="#1d4ed8", outline="")
        valid = set(self.state.get("valid_actions", []))
        last_col = self.state.get("last_action")
        for col in range(cols):
            arrow_tag = f"action_arrow_{col}"
            hit_tag = f"action_hit_{col}"
            if col in valid:
                normal = TEAL if self._interactive(col) else "#527e85"
                self.canvas.create_polygon(
                    x0 + (col + .5) * cell - 12, y0 - 48,
                    x0 + (col + .5) * cell + 12, y0 - 48,
                    x0 + (col + .5) * cell, y0 - 30,
                    fill=normal, outline="", tags=(arrow_tag,),
                )
                self.canvas.create_rectangle(x0 + col * cell, y0 - 58,
                                             x0 + (col + 1) * cell, y0 + board_h,
                                             fill="", outline="", tags=(hit_tag,))
                if self._interactive(col):
                    for tag in (arrow_tag, hit_tag):
                        self.canvas.tag_bind(
                            tag, "<Button-1>",
                            lambda _e, action=col: self.play_action(action),
                        )
                        self.canvas.tag_bind(
                            tag, "<Enter>",
                            lambda _e, arrow=arrow_tag: (
                                self.canvas.configure(cursor="hand2"),
                                self.canvas.itemconfigure(arrow, fill="#ccfbf1"),
                            ),
                        )
                        self.canvas.tag_bind(
                            tag, "<Leave>",
                            lambda _e, arrow=arrow_tag, colour=normal: (
                                self.canvas.configure(cursor="arrow"),
                                self.canvas.itemconfigure(arrow, fill=colour),
                            ),
                        )
            for row in range(rows):
                cx, cy = x0 + (col + .5) * cell, y0 + (row + .5) * cell
                piece = int(board[row][col])
                fill = PANEL if piece == 0 else TEAL if piece == 1 else ORANGE
                outline = "#93c5fd"
                if col == last_col and piece and (
                    row == rows - 1 or int(board[row + 1][col]) != 0
                ):
                    outline = "#fde68a"
                pad = cell * .13
                self.canvas.create_oval(cx - cell / 2 + pad, cy - cell / 2 + pad,
                                        cx + cell / 2 - pad, cy + cell / 2 - pad,
                                        fill=fill, outline=outline, width=2)

    def _draw_mancala(self):
        board = self.state["board"]
        n = self.state["size"]
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        total_w = min(width - 110, 760)
        total_h = min(height - 150, 340)
        x0, y0 = (width - total_w) / 2, (height - total_h) / 2 + 10
        _rounded_rectangle(self.canvas, x0, y0, x0 + total_w, y0 + total_h,
                           radius=42, fill="#5a3825", outline="#9a6341", width=3)
        store_w = total_w * .13
        pit_area_left = x0 + store_w + 22
        pit_area_right = x0 + total_w - store_w - 22
        step = (pit_area_right - pit_area_left) / n
        pit_rx = min(step * .38, 46)
        pit_ry = total_h * .20
        top_y, bottom_y = y0 + total_h * .29, y0 + total_h * .71
        valid = set(self.state.get("valid_actions", []))
        last = self.state.get("last_action")
        # Stores: second on the left, first on the right.
        for cx, index, colour in (
            (x0 + store_w / 2 + 10, 2 * n + 1, ORANGE),
            (x0 + total_w - store_w / 2 - 10, n, TEAL),
        ):
            self.canvas.create_oval(cx - store_w * .36, y0 + 28, cx + store_w * .36,
                                    y0 + total_h - 28, fill="#372317", outline=colour, width=3)
            self.canvas.create_text(cx, y0 + total_h / 2, text=str(int(board[index])),
                                    fill=TEXT, font=("Segoe UI Semibold", 22))
        for col in range(n):
            cx = pit_area_left + (col + .5) * step
            first_action = col
            second_action = n - 1 - col
            for cy, action, index, colour in (
                (bottom_y, first_action, first_action, TEAL),
                (top_y, second_action, n + 1 + second_action, ORANGE),
            ):
                tag = f"action_{action}_{index}"
                interactive = action in valid and self._interactive(action) and (
                    (self.state["current_player"] == 1 and cy == bottom_y)
                    or (self.state["current_player"] == -1 and cy == top_y)
                )
                fill = "#563823" if not interactive else "#6b4d32"
                outline = "#fde68a" if action == last and (
                    (self.state["current_player"] == -1 and cy == bottom_y)
                    or (self.state["current_player"] == 1 and cy == top_y)
                ) else colour
                self.canvas.create_oval(cx - pit_rx, cy - pit_ry, cx + pit_rx, cy + pit_ry,
                                        fill=fill, outline=outline, width=3, tags=(tag,))
                self.canvas.create_text(cx, cy, text=str(int(board[index])), fill=TEXT,
                                        font=("Segoe UI Semibold", 18), tags=(tag,))
                if interactive:
                    self.canvas.tag_bind(tag, "<Button-1>",
                                         lambda _e, a=action: self.play_action(a))
                    self.canvas.tag_bind(tag, "<Enter>",
                                         lambda _e: self.canvas.configure(cursor="hand2"))
                    self.canvas.tag_bind(tag, "<Leave>",
                                         lambda _e: self.canvas.configure(cursor="arrow"))
        self.canvas.create_text(width / 2, y0 - 28, text="後手の穴", fill=ORANGE,
                                font=("Segoe UI Semibold", 10))
        self.canvas.create_text(width / 2, y0 + total_h + 28, text="先手の穴", fill=TEAL,
                                font=("Segoe UI Semibold", 10))


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--friends", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    base_dir = Path(__file__).resolve().parent
    if args.catalog_only:
        models = scan_models(base_dir / "experiments")
        for model in models:
            print(
                f"{model.game}\tsize={model.size}\tseed={model.seed}\t"
                f"generation={model.checkpoints[0].generation}"
            )
        return 0
    root = tk.Tk()
    ArenaUI(root, base_dir, smoke_test=args.smoke_test, friends_mode=args.friends)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
