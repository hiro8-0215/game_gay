"""Isolated game engine used by the trained-model desktop arena.

The UI deliberately starts one worker per match.  Othello/Mancala share a
mutable configuration module while Connect Four/Hex use a separate one, so a
fresh process is the safest way to switch games without contaminating model
construction or checkpoint identity.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np


MESSAGE_PREFIX = "@@AZ_UI@@"


def _emit(message_type: str, **payload) -> None:
    print(
        MESSAGE_PREFIX
        + json.dumps({"type": message_type, **payload}, ensure_ascii=False),
        flush=True,
    )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--human-player", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--mode", choices=("human-ai", "human-human"), default="human-ai")
    parser.add_argument("--simulations", type=int, choices=(25, 50, 100, 200), default=200)
    return parser.parse_args()


def _prepare_environment(protocol: dict) -> tuple[str, int, int]:
    game_name = str(protocol["game"]).lower()
    size = int(protocol["size"])
    seed = int(protocol["seed"])
    checkpoint_interval = int(protocol.get("checkpoint_interval", 5))

    for name in tuple(os.environ):
        if name.startswith("AZ_") or name.startswith("CG_"):
            os.environ.pop(name, None)

    if game_name in {"othello", "mancala"}:
        os.environ.update({
            "AZ_GAME": game_name,
            "AZ_SIZE": str(size),
            "AZ_SEED": str(seed),
            # The requested stopping generation does not affect inference.
            # Mancala-v1 must retain its registered declaration of Gen 200.
            "AZ_NUM_ITERS": "200" if game_name == "mancala" else "500",
            "AZ_ONLINE_EVAL": "off",
            "AZ_4X4_EVERY_GEN_CHECKPOINTS": (
                "on" if checkpoint_interval == 1 else "off"
            ),
        })
    elif game_name in {"connect4", "hex"}:
        os.environ.update({
            "CG_GAME": game_name,
            "CG_SIZE": str(size),
            "CG_SEED": str(seed),
            "CG_NUM_ITERS": "500",
            "CG_ONLINE_EVAL": "off",
            "CG_4X4_EVERY_GEN_CHECKPOINTS": (
                "on" if checkpoint_interval == 1 else "off"
            ),
        })
    else:
        raise ValueError(f"Unsupported game in manifest: {game_name}")
    return game_name, size, seed


def _game_and_network(game_name: str, size: int):
    if game_name == "othello":
        from othello.OthelloGame import OthelloGame
        from othello.pytorch.NNet import NNetWrapper

        return OthelloGame(size), NNetWrapper
    if game_name == "mancala":
        from mancala_protocol import apply

        apply()
        from mancala.MancalaGame import MancalaGame
        from mancala.pytorch.NNet import NNetWrapper

        return MancalaGame(size), NNetWrapper

    import crossgame_config as cross_config
    from crossgame_nnet import NNetWrapper

    if game_name == "connect4":
        from connect4.FixedConnect4Game import FixedConnect4Game

        return FixedConnect4Game(), NNetWrapper
    from hex.HexGame import HexGame

    return HexGame(cross_config.SIZE), NNetWrapper


def _game_only(game_name: str, size: int):
    """Human-only matches need the original rules, but no network or GPU."""
    if game_name == "othello":
        from othello.OthelloGame import OthelloGame
        return OthelloGame(size)
    if game_name == "mancala":
        from mancala_protocol import apply
        apply()
        from mancala.MancalaGame import MancalaGame
        return MancalaGame(size)
    if game_name == "connect4":
        from connect4.FixedConnect4Game import FixedConnect4Game
        return FixedConnect4Game()
    from hex.HexGame import HexGame
    return HexGame(size)


def _identity_fields(protocol: dict) -> dict:
    keys = (
        "game",
        "size",
        "seed",
        "protocol_version",
        "implementation_version",
        "model_channels",
        "model_width",
        "residual_blocks",
        "value_head_hidden",
    )
    return {key: protocol.get(key) for key in keys if key in protocol}


class Match:
    def __init__(
        self,
        game,
        model,
        protocol: dict,
        game_name: str,
        size: int,
        seed: int,
        human_player: int,
        simulations: int,
        generation: int,
        mode: str = "human-ai",
    ):
        if mode == "human-ai":
            from MCTS import MCTS
            from utils import dotdict

        self.game = game
        self.model = model
        self.protocol = protocol
        self.game_name = game_name
        self.size = size
        self.seed = seed
        self.human_player = int(human_player)
        self.simulations = int(simulations)
        self.generation = int(generation)
        self.mode = mode
        self._mcts_class = MCTS if mode == "human-ai" else None
        mcts_options = {
            "numMCTSSims": self.simulations,
            "cpuct_base": float(protocol.get("cpuct_base", 1.25)),
            "cpuct_init": float(protocol.get("cpuct_init", 19_652.0)),
            "dirichletTotalConcentration": float(
                protocol.get("dirichlet_total_concentration", 10.0)
            ),
            # Human matches are evaluation, so no root noise is added.
            "dirichletEpsilon": 0.0,
        }
        self._mcts_args = dotdict(mcts_options) if mode == "human-ai" else None
        self.board = None
        self.player = 1
        self.move_count = 0
        self.last_action = None
        self.notice = ""
        self.history: list[tuple[np.ndarray, int, int, int | None, str]] = []
        self.mcts = None
        self.reset()

    def _new_mcts(self):
        self.mcts = (
            self._mcts_class(self.game, self.model, self._mcts_args)
            if self.mode == "human-ai" else None
        )

    def reset(self):
        self.board = np.asarray(self.game.getInitBoard()).copy()
        self.player = 1
        self.move_count = 0
        self.last_action = None
        self.notice = "対局を開始しました"
        self.history = []
        self._new_mcts()

    def _terminal_value_for_human(self) -> float:
        return float(self.game.getGameEnded(self.board, self.human_player))

    def is_terminal(self) -> bool:
        return self._terminal_value_for_human() != 0.0

    def _canonical_valid_actions(self) -> list[int]:
        canonical = self.game.getCanonicalForm(self.board, self.player)
        valids = np.asarray(self.game.getValidMoves(canonical, 1))
        return [int(action) for action in np.flatnonzero(valids)]

    def _display_action(self, canonical_action: int, player: int | None = None) -> int:
        player = self.player if player is None else int(player)
        action = int(canonical_action)
        if self.game_name == "hex" and player == -1:
            row, col = divmod(action, self.size)
            return col * self.size + row
        return action

    def _canonical_action(self, display_action: int) -> int:
        action = int(display_action)
        if self.game_name == "hex" and self.player == -1:
            row, col = divmod(action, self.size)
            return col * self.size + row
        return action

    def valid_display_actions(self) -> list[int]:
        return [
            self._display_action(action)
            for action in self._canonical_valid_actions()
        ]

    def _remember(self):
        self.history.append((
            np.asarray(self.board).copy(),
            int(self.player),
            int(self.move_count),
            self.last_action,
            self.notice,
        ))

    def _apply(self, canonical_action: int, actor_label: str):
        player_who_moved = int(self.player)
        self._remember()
        self.board, self.player = self.game.getNextState(
            self.board, self.player, int(canonical_action)
        )
        self.board = np.asarray(self.board).copy()
        self.last_action = self._display_action(
            canonical_action, player=player_who_moved
        )
        self.move_count += 1
        extra = int(self.player) == player_who_moved
        self.notice = f"{actor_label}が着手しました"
        if extra:
            self.notice += "（もう一度同じ手番）"

    def normalize_forced_passes(self) -> bool:
        changed = False
        pass_action = self.size * self.size if self.game_name == "othello" else None
        while not self.is_terminal():
            valid = self._canonical_valid_actions()
            if pass_action is None or valid != [pass_action]:
                break
            actor = self._actor_label(self.player)
            self._apply(pass_action, actor)
            self.notice = f"{actor}は合法手がないため自動でパスしました"
            changed = True
        return changed

    def human_move(self, display_action: int):
        if self.is_terminal():
            raise ValueError("対局はすでに終了しています")
        if self.mode == "human-ai" and self.player != self.human_player:
            raise ValueError("現在はAIの手番です")
        action = self._canonical_action(display_action)
        if action not in self._canonical_valid_actions():
            raise ValueError("その場所には着手できません")
        self._apply(action, self._actor_label(self.player))

    def _actor_label(self, player: int) -> str:
        if self.mode == "human-human":
            return "先手" if player == 1 else "後手"
        return "あなた" if player == self.human_player else "AI"

    def ai_move(self) -> tuple[int, list[float]]:
        if self.mode != "human-ai":
            raise ValueError("この対局ではAIを使用しません")
        if self.is_terminal():
            raise ValueError("対局はすでに終了しています")
        if self.player == self.human_player:
            raise ValueError("現在はあなたの手番です")
        canonical = self.game.getCanonicalForm(self.board, self.player)
        policy = self.mcts.getActionProb(canonical, temp=0)
        action = int(np.argmax(policy))
        display_action = self._display_action(action)
        self._apply(action, "AI")
        return display_action, [float(value) for value in policy]

    def undo_to_human_turn(self) -> bool:
        if self.mode == "human-human":
            if not self.history:
                return False
            # A forced Othello pass is automatic, so undo the preceding
            # player's move as well instead of immediately passing again.
            pass_action = self.size * self.size if self.game_name == "othello" else None
            while self.history:
                undone_action = self.last_action
                self.board, self.player, self.move_count, self.last_action, _ = self.history.pop()
                if undone_action != pass_action:
                    break
            self.board = np.asarray(self.board).copy()
            self.notice = "一手戻しました"
            self._new_mcts()
            return True
        restored = None
        while self.history:
            candidate = self.history.pop()
            restored = candidate
            if int(candidate[1]) == self.human_player:
                break
        if restored is None or int(restored[1]) != self.human_player:
            return False
        self.board, self.player, self.move_count, self.last_action, _ = restored
        self.board = np.asarray(self.board).copy()
        self.notice = "直前のあなたの手まで戻しました"
        self._new_mcts()
        return True

    def _scores(self) -> dict:
        board = np.asarray(self.board)
        if self.game_name == "mancala":
            return {
                "first": int(board[self.size]),
                "second": int(board[2 * self.size + 1]),
            }
        return {
            "first": int(np.count_nonzero(board == 1)),
            "second": int(np.count_nonzero(board == -1)),
        }

    def state(self) -> dict:
        terminal = self.is_terminal()
        outcome = None
        if terminal:
            value = self._terminal_value_for_human()
            if abs(value) < 1e-3:
                outcome = "draw"
            elif value > 0:
                outcome = "first_win" if self.mode == "human-human" else "human_win"
            else:
                outcome = "second_win" if self.mode == "human-human" else "ai_win"
        return {
            "mode": self.mode,
            "game": self.game_name,
            "size": self.size,
            "seed": self.seed,
            "generation": self.generation,
            "simulations": self.simulations,
            "human_player": self.human_player,
            "current_player": int(self.player),
            "turn": (
                "finished" if terminal
                else "human" if self.mode == "human-human" or self.player == self.human_player
                else "ai"
            ),
            "terminal": terminal,
            "outcome": outcome,
            "board": np.asarray(self.board).astype(int).tolist(),
            "valid_actions": [] if terminal else self.valid_display_actions(),
            "last_action": self.last_action,
            "move_count": self.move_count,
            "scores": self._scores(),
            "notice": self.notice,
            "can_undo": bool(self.history),
        }


def _read_command() -> dict | None:
    line = sys.stdin.readline()
    if not line:
        return None
    return json.loads(line)


def _run() -> int:
    args = _arguments()
    run_dir = args.run_dir.resolve()
    manifest_path = run_dir / "run_config.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"run_config.json is missing: {run_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = manifest["protocol"]
    game_name, size, seed = _prepare_environment(protocol)
    if args.mode == "human-human":
        game = _game_only(game_name, size)
        model = None
        generation = 0
        device = "モデル不要（2人対戦）"
        checkpoint_name = "なし"
    else:
        if not args.checkpoint:
            raise ValueError("AI対戦にはcheckpointが必要です")
        checkpoint_path = run_dir / args.checkpoint
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint is missing: {checkpoint_path}")
        game, wrapper_class = _game_and_network(game_name, size)
        model = wrapper_class(game)
        saved = model.load_checkpoint(
            str(run_dir),
            checkpoint_path.name,
            load_training_state=False,
            restore_rng=False,
            # Persistence-only amendments can make the checkpoint's interval
            # differ from the immutable run manifest. Identity is checked below.
            validate_protocol=False,
        )
        saved_protocol = saved.get("protocol") or {}
        expected_identity = _identity_fields(protocol)
        saved_identity = _identity_fields(saved_protocol)
        for key in ("game", "size", "seed"):
            if key in saved_identity and saved_identity[key] != expected_identity.get(key):
                raise ValueError(
                    f"Checkpoint {key}={saved_identity[key]!r} does not match "
                    f"manifest {expected_identity.get(key)!r}"
                )
        model.nnet.eval()
        generation = int(saved.get("iteration") or 0)
        device = str(model.device)
        checkpoint_name = checkpoint_path.name
    match = Match(
        game=game,
        model=model,
        protocol=protocol,
        game_name=game_name,
        size=size,
        seed=seed,
        human_player=args.human_player,
        simulations=args.simulations,
        generation=generation,
        mode=args.mode,
    )

    _emit(
        "ready",
        run_name=run_dir.name,
        checkpoint=checkpoint_name,
        device=device,
        state=match.state(),
    )

    while True:
        match.normalize_forced_passes()
        state = match.state()
        _emit("state", state=state)

        if not state["terminal"] and state["turn"] == "ai":
            _emit("thinking", simulations=match.simulations)
            action, policy = match.ai_move()
            _emit("ai_move", action=action, policy=policy)
            continue

        command = _read_command()
        if command is None or command.get("command") == "quit":
            return 0
        try:
            name = command.get("command")
            if name == "move":
                match.human_move(int(command["action"]))
            elif name == "undo":
                if not match.undo_to_human_turn():
                    raise ValueError("これ以上戻せません")
            elif name == "reset":
                match.reset()
            else:
                raise ValueError(f"Unknown command: {name}")
        except Exception as exc:
            _emit("error", message=str(exc), state=match.state())


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    try:
        return _run()
    except Exception as exc:
        _emit("fatal", message=str(exc), traceback=traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
