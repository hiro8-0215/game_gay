#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

#ifndef PLACEMENT_MCTS_SOURCE_SHA256
#define PLACEMENT_MCTS_SOURCE_SHA256 "unknown"
#endif

class PlacementGame {
public:
    enum class Kind { Connect4, Hex };

    PlacementGame(const std::string& name, int rows_value, int cols_value, int win_value)
        : rows(rows_value), cols(cols_value), win_length(win_value) {
        if (name == "connect4") {
            kind = Kind::Connect4;
            if (rows != 6 || cols != 7 || win_length != 4) {
                throw std::invalid_argument("native Connect Four must be standard 7x6 connect-4");
            }
        } else if (name == "hex") {
            kind = Kind::Hex;
            if (rows <= 0 || rows != cols) {
                throw std::invalid_argument("native Hex requires a positive square board");
            }
        } else {
            throw std::invalid_argument("game must be connect4 or hex");
        }
    }

    int board_cells() const { return rows * cols; }
    int action_size() const { return kind == Kind::Connect4 ? cols : rows * cols; }
    int max_moves() const { return rows * cols; }

    std::vector<int> initial_board() const {
        return std::vector<int>(board_cells(), 0);
    }

    std::vector<int> valid_moves(const std::vector<int>& board, int player) const {
        std::vector<int> valid(action_size(), 0);
        if (kind == Kind::Connect4) {
            for (int col = 0; col < cols; ++col) {
                valid[col] = board[col] == 0 ? 1 : 0;
            }
            return valid;
        }
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                int action_row = row;
                int action_col = col;
                if (player == -1) {
                    action_row = col;
                    action_col = row;
                }
                valid[action_row * cols + action_col] = board[row * cols + col] == 0 ? 1 : 0;
            }
        }
        return valid;
    }

    std::pair<std::vector<int>, int> next_state(
        const std::vector<int>& source, int player, int action
    ) const {
        if (action < 0 || action >= action_size()) {
            throw std::invalid_argument("action outside action space");
        }
        std::vector<int> board = source;
        if (kind == Kind::Connect4) {
            int row = rows - 1;
            while (row >= 0 && board[row * cols + action] != 0) --row;
            if (row < 0) throw std::invalid_argument("Connect Four column is full");
            board[row * cols + action] = player;
        } else {
            int row = action / cols;
            int col = action % cols;
            if (player == -1) std::swap(row, col);
            if (board[row * cols + col] != 0) {
                throw std::invalid_argument("Hex cell is occupied");
            }
            board[row * cols + col] = player;
        }
        return {std::move(board), -player};
    }

    std::vector<int> canonical(const std::vector<int>& board, int player) const {
        std::vector<int> result(board_cells(), 0);
        if (kind == Kind::Hex && player == -1) {
            for (int row = 0; row < rows; ++row) {
                for (int col = 0; col < cols; ++col) {
                    result[col * cols + row] = -board[row * cols + col];
                }
            }
        } else {
            for (int index = 0; index < board_cells(); ++index) {
                result[index] = board[index] * player;
            }
        }
        return result;
    }

    int game_ended(const std::vector<int>& board, int player) const {
        int winner = kind == Kind::Connect4 ? connect4_winner(board) : hex_winner(board);
        if (winner != 0) return winner == player ? 1 : -1;
        if (std::none_of(board.begin(), board.end(), [](int value) { return value == 0; })) {
            return 2;
        }
        return 0;
    }

    int rows;
    int cols;

private:
    Kind kind;
    int win_length;

    int connect4_winner(const std::vector<int>& board) const {
        const int directions[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                int player = board[row * cols + col];
                if (player == 0) continue;
                for (const auto& direction : directions) {
                    int end_row = row + (win_length - 1) * direction[0];
                    int end_col = col + (win_length - 1) * direction[1];
                    if (end_row < 0 || end_row >= rows || end_col < 0 || end_col >= cols) continue;
                    bool won = true;
                    for (int step = 1; step < win_length; ++step) {
                        int check_row = row + step * direction[0];
                        int check_col = col + step * direction[1];
                        if (board[check_row * cols + check_col] != player) {
                            won = false;
                            break;
                        }
                    }
                    if (won) return player;
                }
            }
        }
        return 0;
    }

    bool hex_connected(const std::vector<int>& board, int player) const {
        static const int directions[6][2] = {
            {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}
        };
        std::queue<std::pair<int, int>> frontier;
        std::vector<unsigned char> visited(board_cells(), 0);
        if (player == 1) {
            for (int col = 0; col < cols; ++col) {
                if (board[col] == 1) {
                    frontier.push({0, col});
                    visited[col] = 1;
                }
            }
        } else {
            for (int row = 0; row < rows; ++row) {
                if (board[row * cols] == -1) {
                    frontier.push({row, 0});
                    visited[row * cols] = 1;
                }
            }
        }
        while (!frontier.empty()) {
            auto [row, col] = frontier.front();
            frontier.pop();
            if ((player == 1 && row == rows - 1) || (player == -1 && col == cols - 1)) {
                return true;
            }
            for (const auto& direction : directions) {
                int next_row = row + direction[0];
                int next_col = col + direction[1];
                if (next_row < 0 || next_row >= rows || next_col < 0 || next_col >= cols) continue;
                int index = next_row * cols + next_col;
                if (!visited[index] && board[index] == player) {
                    visited[index] = 1;
                    frontier.push({next_row, next_col});
                }
            }
        }
        return false;
    }

    int hex_winner(const std::vector<int>& board) const {
        if (hex_connected(board, 1)) return 1;
        if (hex_connected(board, -1)) return -1;
        return 0;
    }
};

struct Node {
    explicit Node(const std::vector<int>& value) : board(value) {}
    std::vector<int> board;
    std::vector<int> valid;
    bool expanded = false;
    bool terminal = false;
    float terminal_value = 0.0f;
    std::vector<float> prior;
    std::vector<float> q;
    std::vector<int> visits;
    std::vector<std::shared_ptr<Node>> children;
};

static int select_action(const std::shared_ptr<Node>& node, float cpuct_base, float cpuct_init) {
    int total_visits = 0;
    for (int count : node->visits) total_visits += count;
    float dynamic_cpuct = cpuct_base + std::log(
        (total_visits + cpuct_init + 1.0f) / cpuct_init
    );
    int best_action = -1;
    float best_score = -1e30f;
    for (int action = 0; action < static_cast<int>(node->valid.size()); ++action) {
        if (!node->valid[action]) continue;
        float exploration;
        if (node->visits[action] > 0) {
            exploration = dynamic_cpuct * node->prior[action]
                * std::sqrt(static_cast<float>(total_visits))
                / (1 + node->visits[action]);
        } else {
            exploration = dynamic_cpuct * node->prior[action]
                * std::sqrt(static_cast<float>(total_visits) + 1e-8f);
        }
        float score = node->q[action] + exploration;
        if (score > best_score) {
            best_score = score;
            best_action = action;
        }
    }
    if (best_action < 0) throw std::runtime_error("MCTS found no valid action");
    return best_action;
}

static void backpropagate(
    const std::vector<std::shared_ptr<Node>>& path,
    const std::vector<int>& actions,
    float leaf_value
) {
    float value = -leaf_value;
    for (int step = static_cast<int>(path.size()) - 2; step >= 0; --step) {
        const auto& parent = path[step];
        int action = actions[step];
        parent->q[action] = (
            parent->visits[action] * parent->q[action] + value
        ) / (parent->visits[action] + 1);
        parent->visits[action]++;
        value = -value;
    }
}

static void expand_node(
    const PlacementGame& game,
    const std::shared_ptr<Node>& node,
    const float* policy
) {
    int actions = game.action_size();
    node->expanded = true;
    node->valid = game.valid_moves(node->board, 1);
    node->prior.assign(actions, 0.0f);
    node->q.assign(actions, 0.0f);
    node->visits.assign(actions, 0);
    node->children.assign(actions, nullptr);
    float total = 0.0f;
    for (int action = 0; action < actions; ++action) {
        node->prior[action] = policy[action] * node->valid[action];
        total += node->prior[action];
    }
    if (total > 0.0f) {
        for (float& probability : node->prior) probability /= total;
    } else {
        int valid_count = 0;
        for (int value : node->valid) valid_count += value;
        if (valid_count <= 0) throw std::runtime_error("expanded non-terminal node has no moves");
        for (int action = 0; action < actions; ++action) {
            if (node->valid[action]) node->prior[action] = 1.0f / valid_count;
        }
    }
}

class ParallelSelfPlay {
private:
    struct GameState {
        std::mt19937 rng;
        int serial = -1;
        std::vector<int> board;
        int player = 1;
        int episode_step = 0;
        std::shared_ptr<Node> root;
        std::vector<std::shared_ptr<Node>> path;
        std::vector<int> actions;
        std::vector<std::vector<int>> history_boards;
        std::vector<std::vector<float>> history_policies;
        std::vector<int> history_players;
        int simulations = 0;
        bool finished = false;
        bool root_noise_applied = false;
    };

    struct CompletedGame {
        std::vector<std::vector<float>> boards;
        std::vector<std::vector<float>> policies;
        std::vector<float> values;
    };

    PlacementGame game;
    int slots;
    int total_games;
    int num_sims;
    float cpuct_base = 1.25f;
    float cpuct_init;
    float dirichlet_total;
    float dirichlet_epsilon;
    int temp_threshold;
    int seed_base;
    int games_started = 0;
    int games_completed = 0;
    std::vector<GameState> states;
    std::vector<CompletedGame> completed;
    std::vector<int> need_evaluation;

    void initialize_slot(int slot, int serial) {
        GameState& state = states[slot];
        state.rng.seed(seed_base + serial);
        state.serial = serial;
        state.board = game.initial_board();
        state.player = 1;
        state.episode_step = 0;
        state.root = std::make_shared<Node>(game.canonical(state.board, state.player));
        state.path.clear();
        state.actions.clear();
        state.history_boards.clear();
        state.history_policies.clear();
        state.history_players.clear();
        state.path.reserve(game.max_moves() + 1);
        state.actions.reserve(game.max_moves());
        state.history_boards.reserve(game.max_moves());
        state.history_policies.reserve(game.max_moves());
        state.history_players.reserve(game.max_moves());
        state.simulations = 0;
        state.finished = false;
        state.root_noise_applied = false;
    }

    void apply_root_noise(GameState& state) {
        int valid_count = 0;
        for (int value : state.root->valid) valid_count += value;
        if (valid_count <= 0) return;
        float alpha = dirichlet_total / valid_count;
        std::gamma_distribution<float> gamma(alpha, 1.0f);
        std::vector<float> noise(game.action_size(), 0.0f);
        float sum = 0.0f;
        for (int action = 0; action < game.action_size(); ++action) {
            if (state.root->valid[action]) {
                noise[action] = gamma(state.rng);
                sum += noise[action];
            }
        }
        if (sum <= 0.0f) return;
        for (int action = 0; action < game.action_size(); ++action) {
            if (state.root->valid[action]) {
                state.root->prior[action] =
                    (1.0f - dirichlet_epsilon) * state.root->prior[action]
                    + dirichlet_epsilon * noise[action] / sum;
            }
        }
        state.root_noise_applied = true;
    }

    void finish_game(int slot, int result) {
        GameState& state = states[slot];
        int reward = result == 1 ? 1 : (result == -1 ? -1 : 0);
        CompletedGame output;
        output.boards.reserve(state.history_boards.size());
        output.policies.reserve(state.history_policies.size());
        output.values.reserve(state.history_players.size());
        for (int index = 0; index < static_cast<int>(state.history_boards.size()); ++index) {
            std::vector<float> board;
            board.reserve(game.board_cells());
            for (int value : state.history_boards[index]) board.push_back(static_cast<float>(value));
            output.boards.push_back(std::move(board));
            output.policies.push_back(state.history_policies[index]);
            output.values.push_back(
                state.history_players[index] == 1 ? static_cast<float>(reward)
                                                  : static_cast<float>(-reward)
            );
        }
        completed[state.serial] = std::move(output);

        bool restart = false;
        int next_serial = -1;
        #pragma omp critical(placement_selfplay_completion)
        {
            games_completed++;
            if (games_started < total_games) {
                next_serial = games_started++;
                restart = true;
            }
        }
        if (restart) initialize_slot(slot, next_serial);
        else state.finished = true;
    }

public:
    ParallelSelfPlay(
        int parallel_games,
        int total_games_value,
        int simulations,
        const std::string& game_name,
        int rows,
        int cols,
        int win_length,
        float cpuct_init_value = 19652.0f,
        float dirichlet_total_value = 10.0f,
        float dirichlet_epsilon_value = 0.25f,
        int temp_threshold_value = 4,
        int seed_value = 42
    ) : game(game_name, rows, cols, win_length),
        slots(std::min(parallel_games, total_games_value)),
        total_games(total_games_value),
        num_sims(simulations),
        cpuct_init(cpuct_init_value),
        dirichlet_total(dirichlet_total_value),
        dirichlet_epsilon(dirichlet_epsilon_value),
        temp_threshold(temp_threshold_value),
        seed_base(seed_value) {
        if (parallel_games <= 0 || total_games <= 0 || num_sims <= 0) {
            throw std::invalid_argument("game counts and simulations must be positive");
        }
        states.resize(slots);
        completed.resize(total_games);
        need_evaluation.reserve(slots);
        for (int slot = 0; slot < slots; ++slot) initialize_slot(slot, slot);
        games_started = slots;
    }

    bool is_finished() const { return games_completed >= total_games; }
    int get_completed_games() const { return games_completed; }

    py::array_t<float> get_states_to_evaluate() {
        need_evaluation.clear();
        std::vector<int> local_need(slots, 0);

        #pragma omp parallel for
        for (int slot = 0; slot < slots; ++slot) {
            GameState& state = states[slot];
            if (state.finished) continue;

            if (state.simulations >= num_sims) {
                int visit_sum = 0;
                for (int count : state.root->visits) visit_sum += count;
                if (visit_sum <= 0) throw std::runtime_error("root has no MCTS visits");
                std::vector<float> policy(game.action_size(), 0.0f);
                int selected = -1;
                if (state.episode_step < temp_threshold) {
                    std::discrete_distribution<int> choice(
                        state.root->visits.begin(), state.root->visits.end()
                    );
                    selected = choice(state.rng);
                    for (int action = 0; action < game.action_size(); ++action) {
                        policy[action] = static_cast<float>(state.root->visits[action]) / visit_sum;
                    }
                } else {
                    int best_visits = -1;
                    for (int action = 0; action < game.action_size(); ++action) {
                        if (state.root->valid[action] && state.root->visits[action] > best_visits) {
                            best_visits = state.root->visits[action];
                            selected = action;
                        }
                    }
                    policy[selected] = 1.0f;
                }
                state.history_boards.push_back(state.root->board);
                state.history_policies.push_back(std::move(policy));
                state.history_players.push_back(state.player);
                auto next = game.next_state(state.board, state.player, selected);
                state.board = std::move(next.first);
                state.player = next.second;
                state.episode_step++;
                int result = game.game_ended(state.board, 1);
                if (result != 0) {
                    finish_game(slot, result);
                    if (states[slot].finished) continue;
                } else {
                    state.root = state.root->children[selected];
                    if (!state.root) {
                        state.root = std::make_shared<Node>(game.canonical(state.board, state.player));
                    }
                    state.simulations = 0;
                    state.root_noise_applied = false;
                }
            }

            if (state.simulations == 0 && state.root->expanded && !state.root_noise_applied) {
                apply_root_noise(state);
            }

            while (state.simulations < num_sims) {
                state.path.clear();
                state.actions.clear();
                std::shared_ptr<Node> current = state.root;
                state.path.push_back(current);
                while (current->expanded) {
                    int action = select_action(current, cpuct_base, cpuct_init);
                    if (!current->children[action]) {
                        auto next = game.next_state(current->board, 1, action);
                        current->children[action] = std::make_shared<Node>(
                            game.canonical(next.first, next.second)
                        );
                    }
                    state.actions.push_back(action);
                    current = current->children[action];
                    state.path.push_back(current);
                    int result = game.game_ended(current->board, 1);
                    if (result != 0) {
                        current->terminal = true;
                        current->terminal_value = result == 1 ? 1.0f : (result == -1 ? -1.0f : 0.0f);
                        break;
                    }
                }
                if (current->terminal) {
                    backpropagate(state.path, state.actions, current->terminal_value);
                    state.simulations++;
                } else {
                    local_need[slot] = 1;
                    break;
                }
            }
        }

        std::vector<float> boards;
        for (int slot = 0; slot < slots; ++slot) {
            if (!local_need[slot]) continue;
            need_evaluation.push_back(slot);
            for (int value : states[slot].path.back()->board) boards.push_back(static_cast<float>(value));
        }
        int count = static_cast<int>(need_evaluation.size());
        return py::array_t<float>({count, 1, game.rows, game.cols}, boards.data());
    }

    void set_evaluations(py::array_t<float> policies, py::array_t<float> values) {
        auto policy_buffer = policies.request();
        auto value_buffer = values.request();
        auto* policy = static_cast<float*>(policy_buffer.ptr);
        auto* value = static_cast<float*>(value_buffer.ptr);
        for (int index = 0; index < static_cast<int>(need_evaluation.size()); ++index) {
            int slot = need_evaluation[index];
            GameState& state = states[slot];
            std::shared_ptr<Node> current = state.path.back();
            expand_node(game, current, policy + index * game.action_size());
            if (state.path.size() == 1 && !state.root_noise_applied) apply_root_noise(state);
            backpropagate(state.path, state.actions, value[index]);
            state.simulations++;
        }
    }

    py::tuple get_train_examples() const {
        size_t count = 0;
        for (const auto& game_output : completed) count += game_output.boards.size();
        std::vector<float> boards;
        std::vector<float> policies;
        std::vector<float> values;
        boards.reserve(count * game.board_cells());
        policies.reserve(count * game.action_size());
        values.reserve(count);
        for (const auto& game_output : completed) {
            for (int index = 0; index < static_cast<int>(game_output.boards.size()); ++index) {
                boards.insert(boards.end(), game_output.boards[index].begin(), game_output.boards[index].end());
                policies.insert(
                    policies.end(), game_output.policies[index].begin(), game_output.policies[index].end()
                );
                values.push_back(game_output.values[index]);
            }
        }
        int examples = static_cast<int>(count);
        return py::make_tuple(
            py::array_t<float>({examples, game.rows, game.cols}, boards.data()),
            py::array_t<float>({examples, game.action_size()}, policies.data()),
            py::array_t<float>({examples}, values.data())
        );
    }
};

class ParallelArena {
private:
    struct ArenaState {
        std::mt19937 rng;
        std::vector<int> board;
        int player = 1;
        int model_for_p1 = 1;
        int model_for_p2 = 2;
        std::shared_ptr<Node> root;
        std::vector<std::shared_ptr<Node>> path;
        std::vector<int> actions;
        int simulations = 0;
        int move_count = 0;
        bool finished = false;
    };

    PlacementGame game;
    int num_games;
    int num_sims;
    float cpuct_base = 1.25f;
    float cpuct_init;
    int opening_random_moves;
    int completed_games = 0;
    std::vector<ArenaState> states;
    std::vector<int> game_results;
    std::vector<int> need_model1;
    std::vector<int> need_model2;
    int m1_wins_first = 0;
    int m2_wins_second = 0;
    int draws_first = 0;
    int m1_wins_second = 0;
    int m2_wins_first = 0;
    int draws_second = 0;

    void record_result(int index, int result) {
        states[index].finished = true;
        game_results[index] = result;
        #pragma omp critical(placement_arena_results)
        {
            completed_games++;
            if (states[index].model_for_p1 == 1) {
                if (result == 2) draws_first++;
                else if (result == 1) m1_wins_first++;
                else m2_wins_second++;
            } else {
                if (result == 2) draws_second++;
                else if (result == 1) m2_wins_first++;
                else m1_wins_second++;
            }
        }
    }

public:
    ParallelArena(
        int total_games,
        int simulations,
        const std::string& game_name,
        int rows,
        int cols,
        int win_length,
        float cpuct_init_value = 19652.0f,
        int seed_base = 4242,
        int opening_moves = 4
    ) : game(game_name, rows, cols, win_length),
        num_games(total_games),
        num_sims(simulations),
        cpuct_init(cpuct_init_value),
        opening_random_moves(opening_moves) {
        if (num_games <= 0 || num_games % 2 != 0 || num_sims <= 0) {
            throw std::invalid_argument("arena needs a positive even game count and positive simulations");
        }
        states.resize(num_games);
        game_results.assign(num_games, 0);
        need_model1.reserve(num_games);
        need_model2.reserve(num_games);
        int pairs = num_games / 2;
        for (int index = 0; index < num_games; ++index) {
            ArenaState& state = states[index];
            state.rng.seed(seed_base + index % pairs);
            state.board = game.initial_board();
            state.player = 1;
            if (index < pairs) {
                state.model_for_p1 = 1;
                state.model_for_p2 = 2;
            } else {
                state.model_for_p1 = 2;
                state.model_for_p2 = 1;
            }
            state.root = std::make_shared<Node>(game.canonical(state.board, state.player));
            state.path.reserve(game.max_moves() + 1);
            state.actions.reserve(game.max_moves());
        }
    }

    bool is_finished() const { return completed_games >= num_games; }
    int get_completed_games() const { return completed_games; }

    py::array_t<float> get_states_to_evaluate(int model_id) {
        std::vector<int>& need = model_id == 1 ? need_model1 : need_model2;
        need.clear();
        std::vector<int> local_need(num_games, 0);

        #pragma omp parallel for
        for (int index = 0; index < num_games; ++index) {
            ArenaState& state = states[index];
            if (state.finished) continue;
            int active_model = state.player == 1 ? state.model_for_p1 : state.model_for_p2;
            if (active_model != model_id) continue;

            if (state.move_count < opening_random_moves && state.simulations == 0) {
                std::vector<int> valid = game.valid_moves(state.board, state.player);
                std::vector<int> actions;
                for (int action = 0; action < game.action_size(); ++action) {
                    if (valid[action]) actions.push_back(action);
                }
                std::uniform_int_distribution<int> choice(0, static_cast<int>(actions.size()) - 1);
                auto next = game.next_state(state.board, state.player, actions[choice(state.rng)]);
                state.board = std::move(next.first);
                state.player = next.second;
                state.move_count++;
                int result = game.game_ended(state.board, 1);
                if (result != 0) record_result(index, result);
                else state.root = std::make_shared<Node>(game.canonical(state.board, state.player));
                continue;
            }

            if (state.simulations >= num_sims) {
                int selected = -1;
                int best_visits = -1;
                for (int action = 0; action < game.action_size(); ++action) {
                    if (state.root->valid[action] && state.root->visits[action] > best_visits) {
                        best_visits = state.root->visits[action];
                        selected = action;
                    }
                }
                auto next = game.next_state(state.board, state.player, selected);
                state.board = std::move(next.first);
                state.player = next.second;
                state.move_count++;
                int result = game.game_ended(state.board, 1);
                if (result != 0) {
                    record_result(index, result);
                    continue;
                }
                state.root = std::make_shared<Node>(game.canonical(state.board, state.player));
                state.simulations = 0;
            }

            while (state.simulations < num_sims && !state.finished) {
                state.path.clear();
                state.actions.clear();
                std::shared_ptr<Node> current = state.root;
                state.path.push_back(current);
                while (current->expanded) {
                    int action = select_action(current, cpuct_base, cpuct_init);
                    if (!current->children[action]) {
                        auto next = game.next_state(current->board, 1, action);
                        current->children[action] = std::make_shared<Node>(
                            game.canonical(next.first, next.second)
                        );
                    }
                    state.actions.push_back(action);
                    current = current->children[action];
                    state.path.push_back(current);
                    int result = game.game_ended(current->board, 1);
                    if (result != 0) {
                        current->terminal = true;
                        current->terminal_value = result == 1 ? 1.0f : (result == -1 ? -1.0f : 0.0f);
                        break;
                    }
                }
                if (current->terminal) {
                    backpropagate(state.path, state.actions, current->terminal_value);
                    state.simulations++;
                } else {
                    local_need[index] = 1;
                    break;
                }
            }
        }

        std::vector<float> boards;
        for (int index = 0; index < num_games; ++index) {
            if (!local_need[index]) continue;
            need.push_back(index);
            for (int value : states[index].path.back()->board) boards.push_back(static_cast<float>(value));
        }
        int count = static_cast<int>(need.size());
        return py::array_t<float>({count, 1, game.rows, game.cols}, boards.data());
    }

    void set_evaluations(int model_id, py::array_t<float> policies, py::array_t<float> values) {
        std::vector<int>& need = model_id == 1 ? need_model1 : need_model2;
        auto policy_buffer = policies.request();
        auto value_buffer = values.request();
        auto* policy = static_cast<float*>(policy_buffer.ptr);
        auto* value = static_cast<float*>(value_buffer.ptr);
        for (int position = 0; position < static_cast<int>(need.size()); ++position) {
            int index = need[position];
            ArenaState& state = states[index];
            expand_node(game, state.path.back(), policy + position * game.action_size());
            backpropagate(state.path, state.actions, value[position]);
            state.simulations++;
        }
    }

    py::tuple get_results() const {
        return py::make_tuple(
            m1_wins_first, m2_wins_second, draws_first,
            m1_wins_second, m2_wins_first, draws_second
        );
    }

    py::array_t<int> get_game_results() const {
        return py::array_t<int>({num_games}, game_results.data());
    }
};

PYBIND11_MODULE(fast_placement, module) {
    module.attr("source_sha256") = PLACEMENT_MCTS_SOURCE_SHA256;
#ifdef _OPENMP
    module.attr("openmp_enabled") = true;
    module.attr("openmp_max_threads") = omp_get_max_threads();
#else
    module.attr("openmp_enabled") = false;
    module.attr("openmp_max_threads") = 1;
#endif

    py::class_<PlacementGame>(module, "NativeGame")
        .def(py::init<const std::string&, int, int, int>())
        .def("initial_board", &PlacementGame::initial_board)
        .def("valid_moves", &PlacementGame::valid_moves)
        .def("next_state", &PlacementGame::next_state)
        .def("canonical", &PlacementGame::canonical)
        .def("game_ended", &PlacementGame::game_ended)
        .def("action_size", &PlacementGame::action_size);

    py::class_<ParallelSelfPlay>(module, "ParallelSelfPlay")
        .def(py::init<int, int, int, const std::string&, int, int, int, float, float, float, int, int>(),
             py::arg("parallel_games"), py::arg("total_games"), py::arg("simulations"),
             py::arg("game"), py::arg("rows"), py::arg("cols"), py::arg("win_length"),
             py::arg("cpuct_init") = 19652.0f,
             py::arg("dirichlet_total") = 10.0f,
             py::arg("dirichlet_epsilon") = 0.25f,
             py::arg("temperature_threshold") = 4,
             py::arg("seed") = 42)
        .def("get_states_to_evaluate", &ParallelSelfPlay::get_states_to_evaluate)
        .def("set_evaluations", &ParallelSelfPlay::set_evaluations)
        .def("is_finished", &ParallelSelfPlay::is_finished)
        .def("get_completed_games", &ParallelSelfPlay::get_completed_games)
        .def("get_train_examples", &ParallelSelfPlay::get_train_examples);

    py::class_<ParallelArena>(module, "ParallelArena")
        .def(py::init<int, int, const std::string&, int, int, int, float, int, int>(),
             py::arg("total_games"), py::arg("simulations"), py::arg("game"),
             py::arg("rows"), py::arg("cols"), py::arg("win_length"),
             py::arg("cpuct_init") = 19652.0f,
             py::arg("seed") = 4242,
             py::arg("opening_random_moves") = 4)
        .def("is_finished", &ParallelArena::is_finished)
        .def("get_completed_games", &ParallelArena::get_completed_games)
        .def("get_states_to_evaluate", &ParallelArena::get_states_to_evaluate)
        .def("set_evaluations", &ParallelArena::set_evaluations)
        .def("get_results", &ParallelArena::get_results)
        .def("get_game_results", &ParallelArena::get_game_results);
}
