"""Self-play, fixed-size replay, training and reproducible persistence."""

from __future__ import annotations

import logging
import math
import time
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import config
from MCTS import MCTS
from replay_buffer import ReplayBuffer
from experiment_utils import (
    atomic_json_dump,
    atomic_npz,
    atomic_write_text,
    capture_rng_state,
    restore_rng_state,
)


log = logging.getLogger(__name__)


class Coach:
    def __init__(self, game, nnet, args, evaluator=None):
        self.game = game
        self.nnet = nnet
        self.args = args
        self.mcts = MCTS(self.game, self.nnet, self.args)
        self.replay_buffer = ReplayBuffer(
            self.args.maxlenOfQueue,
            np.asarray(self.game.getInitBoard()).shape,
            self.game.getActionSize(),
        )
        self.evaluator = evaluator
        self.checkpoint_dir = Path(self.args.checkpoint)
        self.archive_dir = self.checkpoint_dir / "selfplay_archives"
        self.metrics_path = self.checkpoint_dir / "metrics.jsonl"
        self.metrics_dir = self.checkpoint_dir / "metrics"
        self.cumulative_used_positions = 0
        self.cumulative_generated_positions = 0

    def executeEpisode(self):
        """Generate one raw, non-augmented self-play game."""
        examples = []
        board = self.game.getInitBoard()
        current_player = 1
        episode_step = 0
        while True:
            canonical = self.game.getCanonicalForm(board, current_player)
            temperature = int(episode_step < self.args.tempThreshold)
            policy = np.asarray(self.mcts.getActionProb(canonical, temp=temperature), dtype=np.float32)
            examples.append((np.asarray(canonical).copy(), current_player, policy))
            action = int(np.random.choice(len(policy), p=policy))
            board, current_player = self.game.getNextState(board, current_player, action)
            episode_step += 1
            result = self.game.getGameEnded(board, current_player)
            if result != 0:
                # Othello/Mancala use a tiny non-zero sentinel to distinguish a
                # terminal draw from an unfinished game.  The learning target
                # for that sentinel is exactly zero.
                terminal_value = 0.0 if abs(float(result)) < 1e-3 else float(result)
                return [
                    (
                        ex_board,
                        ex_policy,
                        float(terminal_value * ((-1) ** (ex_player != current_player))),
                    )
                    for ex_board, ex_player, ex_policy in examples
                ]

    def learn(self, start_iter=1):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self._load_cumulative_totals(start_iter - 1)
        self._rebuild_metrics_jsonl(start_iter - 1)

        if start_iter == 1:
            self.nnet.save_checkpoint(
                folder=str(self.checkpoint_dir),
                filename=self.getCheckpointFile(0),
                iteration=0,
                training_state=False,
            )

        for iteration in range(start_iter, self.args.numIters + 1):
            log.info("Starting Iter #%s", iteration)
            iteration_start = time.perf_counter()
            selfplay_start = time.perf_counter()
            used_examples, generated_examples, selfplay_stats = self._collect_selfplay_positions(
                model_generation=iteration - 1
            )
            selfplay_seconds = time.perf_counter() - selfplay_start
            used_count = len(used_examples[2])
            generated_count = len(generated_examples[2])

            archive_start = time.perf_counter()
            self._archive_generation(
                model_generation=iteration - 1,
                examples=generated_examples,
                used_count=used_count,
                stats=selfplay_stats,
            )
            archive_seconds = time.perf_counter() - archive_start
            self.replay_buffer.extend(*used_examples)
            self.cumulative_used_positions += used_count
            self.cumulative_generated_positions += generated_count

            train_start = time.perf_counter()
            train_stats = self.nnet.train(self.replay_buffer)
            train_seconds = time.perf_counter() - train_start

            evaluation = None
            evaluation_seconds = 0.0
            if self.evaluator is not None:
                # Evaluation constructs a comparison network.  Preserve the
                # training RNG stream so analysis frequency cannot influence
                # the next generation's optimization or Python self-play.
                training_rng = capture_rng_state()
                evaluation_start = time.perf_counter()
                try:
                    evaluation = self.evaluator.evaluate(self, iteration)
                finally:
                    evaluation_seconds = time.perf_counter() - evaluation_start
                    restore_rng_state(training_rng)

            row = {
                "iteration": iteration,
                "model_generation_used_for_selfplay": iteration - 1,
                "seed": config.SEED,
                "used_positions": used_count,
                "generated_positions": generated_count,
                "cumulative_used_positions": self.cumulative_used_positions,
                "cumulative_generated_positions": self.cumulative_generated_positions,
                "replay_size": len(self.replay_buffer),
                "replay_ram_capacity_bytes": self.replay_buffer.storage_bytes,
                "selfplay_games": selfplay_stats["games"],
                "nn_leaf_evaluations": selfplay_stats["nn_leaf_evaluations"],
                "selfplay_seconds": selfplay_seconds,
                "archive_seconds": archive_seconds,
                "training_seconds": train_seconds,
                "evaluation_seconds": evaluation_seconds,
                "checkpoint_seconds": None,
                "iteration_wall_seconds": None,
                "other_overhead_seconds": None,
                "metrics_commit_state": "pending",
                "timing_incomplete": True,
                **train_stats,
            }
            if evaluation:
                row["evaluation"] = evaluation
            # Write the row before the checkpoint as a pending atomic record.
            # On restart, JSONL is rebuilt only through the latest committed
            # checkpoint, so a pre-checkpoint crash cannot create a false row.
            self.metrics_dir.mkdir(parents=True, exist_ok=True)
            atomic_json_dump(
                self.metrics_dir / f"iteration_{iteration:06d}.json",
                row,
            )

            checkpoint_start = time.perf_counter()
            if iteration % config.checkpoint_interval() == 0:
                self.nnet.save_checkpoint(
                    folder=str(self.checkpoint_dir),
                    filename=self.getCheckpointFile(iteration),
                    iteration=iteration,
                    training_state=False,
                )
            # The full-state restart file is the generation commit marker and
            # is written last.  If an earlier snapshot write is interrupted,
            # restart safely repeats that generation from the previous marker.
            self.nnet.save_checkpoint(
                folder=str(self.checkpoint_dir),
                filename="best.pth.tar",
                iteration=iteration,
                training_state=True,
            )
            checkpoint_seconds = time.perf_counter() - checkpoint_start
            iteration_wall_seconds = time.perf_counter() - iteration_start
            measured_phases = (
                selfplay_seconds
                + archive_seconds
                + train_seconds
                + evaluation_seconds
                + checkpoint_seconds
            )
            row.update({
                "checkpoint_seconds": checkpoint_seconds,
                "iteration_wall_seconds": iteration_wall_seconds,
                "other_overhead_seconds": max(0.0, iteration_wall_seconds - measured_phases),
                "metrics_commit_state": "committed",
                "timing_incomplete": False,
            })
            atomic_json_dump(
                self.metrics_dir / f"iteration_{iteration:06d}.json",
                row,
            )
            self._rebuild_metrics_jsonl(iteration)

    def _collect_selfplay_positions(self, model_generation):
        target = int(self.args.selfPlayPositions)
        try:
            import fast_mcts
            use_cpp = config.GAME == "othello"
        except ImportError:
            fast_mcts = None
            use_cpp = False

        if config.GAME != "othello" and fast_mcts is not None:
            log.info("fast_mcts is Othello-only; using the correct Python MCTS for %s", config.GAME)

        if use_cpp:
            return self._collect_cpp(target, model_generation, fast_mcts)
        return self._collect_python(target)

    def _collect_cpp(self, target, model_generation, fast_mcts):
        all_boards = []
        all_policies = []
        all_values = []
        generated = 0
        total_games = 0
        total_evaluations = 0
        average_positions_per_game = float(config.max_playable_moves())
        batch_index = 0
        self.nnet.nnet.eval()

        with tqdm(total=target, desc="Self Play Positions") as progress:
            while generated < target:
                remaining = target - generated
                batch_games = max(1, math.ceil(remaining / max(1.0, average_positions_per_game)))
                batch_games = min(config.SELF_PLAY_PARALLEL_GAMES, batch_games)
                seed_base = config.SEED + model_generation * 1_000_000 + batch_index * 10_000
                engine = fast_mcts.ParallelSelfPlay(
                    min(config.SELF_PLAY_PARALLEL_GAMES, batch_games),
                    batch_games,
                    self.args.numMCTSSims,
                    self.game.n,
                    float(self.args.cpuct_init),
                    float(self.args.dirichletTotalConcentration),
                    float(self.args.dirichletEpsilon),
                    int(self.args.tempThreshold),
                    int(seed_base),
                )
                while not engine.is_finished():
                    boards = engine.get_states_to_evaluate()
                    if boards.shape[0] == 0:
                        continue
                    total_evaluations += int(boards.shape[0])
                    boards_t = torch.as_tensor(boards, dtype=torch.float32, device=self.nnet.device)
                    with torch.inference_mode(), torch.amp.autocast(
                        "cuda", enabled=self.nnet.device.type == "cuda"
                    ):
                        policies, values = self.nnet.nnet(boards_t)
                        policies = torch.exp(policies)
                    engine.set_evaluations(
                        policies.cpu().numpy(),
                        values.cpu().numpy().reshape(-1),
                    )

                completed_games = int(engine.get_completed_games())
                if completed_games != batch_games:
                    raise RuntimeError(
                        f"Native self-play completed {completed_games} games; "
                        f"expected {batch_games}"
                    )

                boards, policies, values = engine.get_train_examples()
                boards = np.asarray(boards, dtype=np.float32)
                policies = np.asarray(policies, dtype=np.float32)
                values = np.asarray(values, dtype=np.float32)
                all_boards.append(boards)
                all_policies.append(policies)
                all_values.append(values)
                total_games += completed_games
                generated += len(boards)
                average_positions_per_game = generated / total_games
                progress.update(min(len(boards), max(0, target - progress.n)))
                batch_index += 1

        boards = np.concatenate(all_boards, axis=0)
        policies = np.concatenate(all_policies, axis=0)
        values = np.concatenate(all_values, axis=0)
        generated_examples = (boards, policies, values)
        used_examples = (boards[:target], policies[:target], values[:target])
        return used_examples, generated_examples, {
            "games": total_games,
            "nn_leaf_evaluations": total_evaluations,
        }

    def _collect_python(self, target):
        generated_examples = []
        games = 0
        with tqdm(total=target, desc="Self Play Positions") as progress:
            while len(generated_examples) < target:
                self.mcts = MCTS(self.game, self.nnet, self.args)
                episode = self.executeEpisode()
                generated_examples.extend(episode)
                games += 1
                progress.update(min(len(episode), max(0, target - progress.n)))
        boards, policies, values = zip(*generated_examples)
        boards = np.asarray(boards, dtype=np.float32)
        policies = np.asarray(policies, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32)
        return (boards[:target], policies[:target], values[:target]), (boards, policies, values), {
            "games": games,
            # Python MCTS calls are not yet instrumented individually.
            "nn_leaf_evaluations": None,
        }

    def _archive_generation(self, model_generation, examples, used_count, stats):
        boards, policies, values = examples
        path = self.archive_dir / f"generation_{model_generation:06d}.npz"
        atomic_npz(
            path,
            boards=np.asarray(boards, dtype=np.float32),
            policies=np.asarray(policies, dtype=np.float32),
            values=np.asarray(values, dtype=np.float32),
            used_count=np.asarray([used_count], dtype=np.int64),
            games=np.asarray([stats["games"]], dtype=np.int64),
            nn_leaf_evaluations=np.asarray([
                -1 if stats["nn_leaf_evaluations"] is None else stats["nn_leaf_evaluations"]
            ], dtype=np.int64),
            model_generation=np.asarray([model_generation], dtype=np.int64),
            seed=np.asarray([config.SEED], dtype=np.int64),
            protocol_version=np.asarray([config.PROTOCOL_VERSION]),
            implementation_version=np.asarray([config.IMPLEMENTATION_VERSION]),
        )

    def loadReplayBuffer(self, checkpoint_generation):
        """Reconstruct exactly the same global sliding window used in-process."""
        self.replay_buffer.clear()
        positions_per_generation = int(self.args.selfPlayPositions)
        generations_needed = math.ceil(self.args.maxlenOfQueue / positions_per_generation)
        first_generation = max(0, checkpoint_generation - generations_needed)
        for generation in range(first_generation, checkpoint_generation):
            path = self.archive_dir / f"generation_{generation:06d}.npz"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing self-play archive required by checkpoint {checkpoint_generation}: {path}"
                )
            with np.load(path, allow_pickle=False) as archive:
                self._validate_archive(archive, generation, path)
                used_count = int(archive["used_count"][0])
                boards = archive["boards"][:used_count]
                policies = archive["policies"][:used_count]
                values = archive["values"][:used_count]
                self.replay_buffer.extend(boards, policies, values)
        if checkpoint_generation > 0 and not self.replay_buffer:
            raise FileNotFoundError(
                f"No self-play archives found for checkpoint generation {checkpoint_generation}"
            )
        log.info("Reconstructed replay buffer with %s raw positions", len(self.replay_buffer))

    def _load_cumulative_totals(self, checkpoint_generation):
        """Derive counters from archives, including crash-before-metrics cases."""
        self.cumulative_used_positions = 0
        self.cumulative_generated_positions = 0
        for model_generation in range(checkpoint_generation):
            path = self.archive_dir / f"generation_{model_generation:06d}.npz"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing archive required by checkpoint {checkpoint_generation}: {path}"
                )
            with np.load(path, allow_pickle=False) as archive:
                self._validate_archive(archive, model_generation, path)
                self.cumulative_used_positions += int(archive["used_count"][0])
                self.cumulative_generated_positions += int(len(archive["boards"]))

    def _validate_archive(self, archive, expected_generation, path):
        required = {
            "boards", "policies", "values", "used_count", "model_generation",
            "seed", "protocol_version",
            "implementation_version",
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Archive {path} is missing fields: {sorted(missing)}")
        generation = int(archive["model_generation"][0])
        seed = int(archive["seed"][0])
        version = str(archive["protocol_version"][0])
        implementation = str(archive["implementation_version"][0])
        used_count = int(archive["used_count"][0])
        generated_count = len(archive["boards"])
        if generation != expected_generation or seed != config.SEED:
            raise ValueError(f"Archive identity mismatch: {path}")
        if version != config.PROTOCOL_VERSION:
            raise ValueError(f"Archive protocol mismatch: {path}")
        if implementation != config.IMPLEMENTATION_VERSION:
            raise ValueError(f"Archive implementation mismatch: {path}")
        if used_count != int(self.args.selfPlayPositions) or used_count > generated_count:
            raise ValueError(f"Archive position-count mismatch: {path}")
        if len(archive["policies"]) != generated_count or len(archive["values"]) != generated_count:
            raise ValueError(f"Archive array-length mismatch: {path}")

    def _rebuild_metrics_jsonl(self, checkpoint_generation):
        """Atomically derive the convenience JSONL from committed row files."""
        rows = []
        if self.metrics_dir.exists():
            for path in sorted(self.metrics_dir.glob("iteration_*.json")):
                try:
                    iteration = int(path.stem.split("_")[-1])
                except ValueError:
                    continue
                if iteration > checkpoint_generation:
                    continue
                with path.open("r", encoding="utf-8") as handle:
                    row = json.load(handle)
                # A checkpoint can have committed just before the final timing
                # rewrite.  Preserve that scientifically useful row, but make
                # its incomplete wall-clock measurement explicit.
                row["timing_incomplete"] = row.get("metrics_commit_state") != "committed"
                rows.append(row)
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        atomic_write_text(self.metrics_path, text)

    @staticmethod
    def getCheckpointFile(iteration):
        return f"checkpoint_{iteration}.pth.tar"
