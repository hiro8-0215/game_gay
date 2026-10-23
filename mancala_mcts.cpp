#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

#ifndef MANCALA_MCTS_SOURCE_SHA256
#define MANCALA_MCTS_SOURCE_SHA256 "unknown"
#endif

class KalahGame {
public:
    explicit KalahGame(int pits) : n(pits), total_size(2 * pits + 2) {
        if (n <= 0) {
            throw std::invalid_argument("Kalah pit count must be positive");
        }
    }

    int action_size() const { return n; }
    int board_size() const { return total_size; }

    std::vector<int> initial_board() const {
        std::vector<int> board(total_size, 0);
        for (int pit = 0; pit < n; ++pit) {
            board[pit] = 4;
            board[pit + n + 1] = 4;
        }
        return board;
    }

    std::vector<int> valid_moves(
        const std::vector<int>& board,
        int player
    ) const {
        check_board(board);
        std::vector<int> valid(n, 0);
        const int start = player == 1 ? 0 : n + 1;
        for (int action = 0; action < n; ++action) {
            valid[action] = board[start + action] > 0 ? 1 : 0;
        }
        return valid;
    }

    bool sweep_if_terminal(std::vector<int>& board) const {
        int first_pits = 0;
        int second_pits = 0;
        for (int pit = 0; pit < n; ++pit) {
            first_pits += board[pit];
            second_pits += board[n + 1 + pit];
        }
        if (first_pits != 0 && second_pits != 0) {
            return false;
        }
        board[n] += first_pits;
        board[2 * n + 1] += second_pits;
        for (int pit = 0; pit < n; ++pit) {
            board[pit] = 0;
            board[n + 1 + pit] = 0;
        }
        return true;
    }

    std::pair<std::vector<int>, int> next_state(
        std::vector<int> board,
        int player,
        int action
    ) const {
        check_board(board);
        if (player != 1 && player != -1) {
            throw std::invalid_argument("Kalah player must be +1 or -1");
        }
        if (action < 0 || action >= n) {
            throw std::out_of_range("Kalah action is outside the player's pits");
        }
        const int pit_index = player == 1 ? action : action + n + 1;
        int stones = board[pit_index];
        if (stones <= 0) {
            throw std::invalid_argument("Kalah action selected an empty pit");
        }
        board[pit_index] = 0;
        const int own_store = player == 1 ? n : 2 * n + 1;
        const int opponent_store = player == 1 ? 2 * n + 1 : n;
        int current = pit_index;
        while (stones > 0) {
            current = (current + 1) % total_size;
            if (current == opponent_store) {
                continue;
            }
            board[current] += 1;
            stones -= 1;
        }

        const bool extra_turn = current == own_store;
        const int own_start = player == 1 ? 0 : n + 1;
        const int own_end = player == 1 ? n : 2 * n + 1;
        if (current >= own_start && current < own_end && board[current] == 1) {
            const int opposite = 2 * n - current;
            // Irving, Donkers & Uiterwijk (2000), Kalah rule 2: capture the
            // final counter even when the opposite pit contains zero stones.
            board[own_store] += board[opposite] + 1;
            board[opposite] = 0;
            board[current] = 0;
        }

        sweep_if_terminal(board);
        return {std::move(board), extra_turn ? player : -player};
    }

    int game_ended(const std::vector<int>& source, int player) const {
        check_board(source);
        std::vector<int> board = source;
        if (!sweep_if_terminal(board)) {
            return 0;
        }
        const int own_store = player == 1 ? n : 2 * n + 1;
        const int opponent_store = player == 1 ? 2 * n + 1 : n;
        if (board[own_store] > board[opponent_store]) return 1;
        if (board[own_store] < board[opponent_store]) return -1;
        return 2;
    }

    int absolute_result(const std::vector<int>& source) const {
        check_board(source);
        std::vector<int> board = source;
        if (!sweep_if_terminal(board)) {
            return 0;
        }
        if (board[n] > board[2 * n + 1]) return 1;
        if (board[n] < board[2 * n + 1]) return -1;
        return 2;
    }

    std::vector<int> canonical(
        const std::vector<int>& board,
        int player
    ) const {
        check_board(board);
        if (player == 1) return board;
        if (player != -1) {
            throw std::invalid_argument("Kalah player must be +1 or -1");
        }
        std::vector<int> result(total_size, 0);
        for (int pit = 0; pit < n; ++pit) {
            result[pit] = board[n + 1 + pit];
            result[n + 1 + pit] = board[pit];
        }
        result[n] = board[2 * n + 1];
        result[2 * n + 1] = board[n];
        return result;
    }

private:
    int n;
    int total_size;

    void check_board(const std::vector<int>& board) const {
        if (static_cast<int>(board.size()) != total_size) {
            throw std::invalid_argument("Kalah board has the wrong length");
        }
    }
};

struct Node {
    explicit Node(std::vector<int> state) : board(std::move(state)) {}

    std::vector<int> board;
    std::vector<int> valid;
    std::vector<float> prior;
    std::vector<float> q;
    std::vector<int> visits;
    std::vector<std::shared_ptr<Node>> children;
    std::vector<unsigned char> same_player_edge;
    bool expanded = false;
    bool terminal = false;
    float terminal_value = 0.0f;
};

struct SearchPath {
    std::vector<std::shared_ptr<Node>> nodes;
    std::vector<int> actions;
    std::vector<unsigned char> same_player_edges;

    void clear() {
        nodes.clear();
        actions.clear();
        same_player_edges.clear();
    }
};

static int select_action(
    const Node& node,
    float cpuct_base,
    float cpuct_init
) {
    int total_visits = 0;
    for (int count : node.visits) total_visits += count;
    const float dynamic_cpuct = cpuct_base + std::log(
        (static_cast<float>(total_visits) + cpuct_init + 1.0f) / cpuct_init
    );
    int best_action = -1;
    float best_score = -1.0e30f;
    for (int action = 0; action < static_cast<int>(node.valid.size()); ++action) {
        if (!node.valid[action]) continue;
        float score;
        if (node.visits[action] > 0) {
            score = node.q[action]
                + dynamic_cpuct * node.prior[action]
                    * std::sqrt(static_cast<float>(total_visits))
                    / static_cast<float>(1 + node.visits[action]);
        } else {
            score = dynamic_cpuct * node.prior[action]
                * std::sqrt(static_cast<float>(total_visits) + 1.0e-8f);
        }
        if (score > best_score) {
            best_score = score;
            best_action = action;
        }
    }
    if (best_action < 0) {
        throw std::runtime_error("MCTS reached a nonterminal node with no legal action");
    }
    return best_action;
}

static void update_path(SearchPath& path, float leaf_value) {
    // Python MCTS returns -v from a leaf.  A normal turn change flips the
    // perspective once; a Kalah extra turn must not flip it.
    float child_return = -leaf_value;
    for (int step = static_cast<int>(path.actions.size()) - 1; step >= 0; --step) {
        const float edge_value = path.same_player_edges[step]
            ? -child_return
            : child_return;
        auto& parent = path.nodes[step];
        const int action = path.actions[step];
        parent->q[action] = (
            parent->visits[action] * parent->q[action] + edge_value
        ) / static_cast<float>(parent->visits[action] + 1);
        parent->visits[action] += 1;
        child_return = -edge_value;
    }
}

static bool advance_search(
    const KalahGame& game,
    const std::shared_ptr<Node>& root,
    SearchPath& path,
    int& simulations_done,
    int simulations_required,
    float cpuct_base,
    float cpuct_init
) {
    while (simulations_done < simulations_required) {
        path.clear();
        auto current = root;
        path.nodes.push_back(current);
        while (current->expanded) {
            const int action = select_action(*current, cpuct_base, cpuct_init);
            if (!current->children[action]) {
                auto next = game.next_state(current->board, 1, action);
                const bool same_player = next.second == 1;
                auto canonical = game.canonical(next.first, next.second);
                current->children[action] = std::make_shared<Node>(
                    std::move(canonical)
                );
                current->same_player_edge[action] = same_player ? 1 : 0;
            }
            path.actions.push_back(action);
            path.same_player_edges.push_back(current->same_player_edge[action]);
            current = current->children[action];
            path.nodes.push_back(current);

            const int result = game.game_ended(current->board, 1);
            if (result != 0) {
                current->terminal = true;
                current->terminal_value = result == 2
                    ? 0.0f
                    : static_cast<float>(result);
                break;
            }
        }
        if (current->terminal) {
            update_path(path, current->terminal_value);
            simulations_done += 1;
            continue;
        }
        return true;
    }
    return false;
}

static void expand_leaf(
    const KalahGame& game,
    SearchPath& path,
    const float* policy,
    float value
) {
    auto leaf = path.nodes.back();
    const int actions = game.action_size();
    leaf->expanded = true;
    leaf->valid = game.valid_moves(leaf->board, 1);
    leaf->prior.assign(actions, 0.0f);
    leaf->q.assign(actions, 0.0f);
    leaf->visits.assign(actions, 0);
    leaf->children.assign(actions, nullptr);
    leaf->same_player_edge.assign(actions, 0);
    float total = 0.0f;
    for (int action = 0; action < actions; ++action) {
        leaf->prior[action] = policy[action] * leaf->valid[action];
        total += leaf->prior[action];
    }
    if (total > 0.0f) {
        for (float& probability : leaf->prior) probability /= total;
    } else {
        int legal_count = 0;
        for (int legal : leaf->valid) legal_count += legal;
        if (legal_count <= 0) {
            throw std::runtime_error("Network expansion found no legal Kalah move");
        }
        for (int action = 0; action < actions; ++action) {
            if (leaf->valid[action]) {
                leaf->prior[action] = 1.0f / static_cast<float>(legal_count);
            }
        }
    }
    update_path(path, value);
}

static py::array_t<float> board_batch_array(
    const std::vector<float>& flat,
    int count,
    int board_size
) {
    py::array_t<float> result({count, 1, board_size});
    if (!flat.empty()) {
        std::memcpy(
            result.mutable_data(),
            flat.data(),
            flat.size() * sizeof(float)
        );
    }
    return result;
}

class ParallelSelfPlay {
public:
    ParallelSelfPlay(
        int parallel_games,
        int total_games,
        int simulations,
        int pits,
        float cpuct_base,
        float cpuct_init,
        float dirichlet_total_concentration,
        float dirichlet_epsilon,
        int temperature_threshold,
        int seed_base
    ) : game(pits),
        slot_count(std::min(parallel_games, total_games)),
        total_games_required(total_games),
        num_simulations(simulations),
        c_base(cpuct_base),
        c_init(cpuct_init),
        noise_total(dirichlet_total_concentration),
        noise_epsilon(dirichlet_epsilon),
        temperature_cutoff(temperature_threshold),
        base_seed(seed_base) {
        if (parallel_games <= 0 || total_games <= 0 || simulations <= 0) {
            throw std::invalid_argument("Self-play counts and simulations must be positive");
        }
        slots.resize(slot_count);
        completed.resize(total_games_required);
        pending_indices.reserve(slot_count);
        for (int index = 0; index < slot_count; ++index) {
            initialize_slot(index, index);
        }
        games_started = slot_count;
    }

    bool is_finished() const { return games_completed >= total_games_required; }
    int get_completed_games() const { return games_completed; }
    long long get_evaluation_count() const { return evaluation_count; }

    py::array_t<float> get_states_to_evaluate() {
        pending_indices.clear();
        std::vector<int> needs(slot_count, 0);

        #pragma omp parallel for
        for (int index = 0; index < slot_count; ++index) {
            auto& state = slots[index];
            if (state.finished) continue;

            if (state.simulations_done >= num_simulations) {
                finish_move(index);
                if (state.finished) continue;
            }

            if (state.simulations_done == 0 && state.root->expanded
                    && !state.root_noise_applied) {
                apply_root_noise(state);
            }
            if (advance_search(
                    game,
                    state.root,
                    state.path,
                    state.simulations_done,
                    num_simulations,
                    c_base,
                    c_init)) {
                needs[index] = 1;
            }
        }

        std::vector<float> flat;
        for (int index = 0; index < slot_count; ++index) {
            if (!needs[index]) continue;
            pending_indices.push_back(index);
            const auto& board = slots[index].path.nodes.back()->board;
            for (int value : board) flat.push_back(static_cast<float>(value));
        }
        return board_batch_array(
            flat,
            static_cast<int>(pending_indices.size()),
            game.board_size()
        );
    }

    void set_evaluations(py::array_t<float> policies, py::array_t<float> values) {
        auto policy_info = policies.request();
        auto value_info = values.request();
        if (policy_info.ndim != 2
                || policy_info.shape[0] != static_cast<py::ssize_t>(pending_indices.size())
                || policy_info.shape[1] != game.action_size()) {
            throw std::invalid_argument("Self-play policy batch has the wrong shape");
        }
        if (value_info.size != static_cast<py::ssize_t>(pending_indices.size())) {
            throw std::invalid_argument("Self-play value batch has the wrong shape");
        }
        const auto* policy = static_cast<const float*>(policy_info.ptr);
        const auto* value = static_cast<const float*>(value_info.ptr);
        for (int batch = 0; batch < static_cast<int>(pending_indices.size()); ++batch) {
            auto& state = slots[pending_indices[batch]];
            expand_leaf(
                game,
                state.path,
                policy + batch * game.action_size(),
                value[batch]
            );
            if (state.path.nodes.size() == 1 && !state.root_noise_applied) {
                apply_root_noise(state);
            }
            state.simulations_done += 1;
        }
        evaluation_count += static_cast<long long>(pending_indices.size());
    }

    py::tuple get_train_examples() const {
        std::size_t example_count = 0;
        for (const auto& game_result : completed) {
            example_count += game_result.boards.size();
        }
        py::array_t<float> boards({
            static_cast<py::ssize_t>(example_count),
            static_cast<py::ssize_t>(1),
            static_cast<py::ssize_t>(game.board_size())
        });
        py::array_t<float> policies({
            static_cast<py::ssize_t>(example_count),
            static_cast<py::ssize_t>(game.action_size())
        });
        py::array_t<float> values(static_cast<py::ssize_t>(example_count));
        float* board_out = boards.mutable_data();
        float* policy_out = policies.mutable_data();
        float* value_out = values.mutable_data();
        std::size_t output = 0;
        for (const auto& game_result : completed) {
            for (std::size_t row = 0; row < game_result.boards.size(); ++row) {
                std::copy(
                    game_result.boards[row].begin(),
                    game_result.boards[row].end(),
                    board_out + output * game.board_size()
                );
                std::copy(
                    game_result.policies[row].begin(),
                    game_result.policies[row].end(),
                    policy_out + output * game.action_size()
                );
                value_out[output] = game_result.values[row];
                output += 1;
            }
        }
        return py::make_tuple(boards, policies, values);
    }

private:
    struct Slot {
        std::mt19937 rng;
        int serial = -1;
        std::vector<int> absolute_board;
        int current_player = 1;
        int episode_step = 0;
        std::shared_ptr<Node> root;
        SearchPath path;
        std::vector<std::vector<float>> history_boards;
        std::vector<std::vector<float>> history_policies;
        std::vector<int> history_players;
        int simulations_done = 0;
        bool root_noise_applied = false;
        bool finished = false;
    };

    struct Completed {
        std::vector<std::vector<float>> boards;
        std::vector<std::vector<float>> policies;
        std::vector<float> values;
    };

    KalahGame game;
    int slot_count;
    int total_games_required;
    int num_simulations;
    float c_base;
    float c_init;
    float noise_total;
    float noise_epsilon;
    int temperature_cutoff;
    int base_seed;
    std::vector<Slot> slots;
    std::vector<Completed> completed;
    std::vector<int> pending_indices;
    int games_started = 0;
    int games_completed = 0;
    long long evaluation_count = 0;

    void initialize_slot(int index, int serial) {
        auto& state = slots[index];
        state.rng.seed(base_seed + serial);
        state.serial = serial;
        state.absolute_board = game.initial_board();
        state.current_player = 1;
        state.episode_step = 0;
        state.root = std::make_shared<Node>(state.absolute_board);
        state.path.clear();
        state.history_boards.clear();
        state.history_policies.clear();
        state.history_players.clear();
        state.simulations_done = 0;
        state.root_noise_applied = false;
        state.finished = false;
    }

    void apply_root_noise(Slot& state) {
        auto& root = state.root;
        int legal_count = 0;
        for (int legal : root->valid) legal_count += legal;
        if (legal_count <= 0) return;
        const float alpha = noise_total / static_cast<float>(legal_count);
        std::gamma_distribution<float> gamma(alpha, 1.0f);
        std::vector<float> noise(game.action_size(), 0.0f);
        float total = 0.0f;
        for (int action = 0; action < game.action_size(); ++action) {
            if (!root->valid[action]) continue;
            noise[action] = gamma(state.rng);
            total += noise[action];
        }
        if (total > 0.0f && noise_epsilon > 0.0f) {
            for (int action = 0; action < game.action_size(); ++action) {
                if (!root->valid[action]) continue;
                root->prior[action] = (1.0f - noise_epsilon) * root->prior[action]
                    + noise_epsilon * noise[action] / total;
            }
        }
        state.root_noise_applied = true;
    }

    int choose_action(Slot& state, std::vector<float>& policy) {
        policy.assign(game.action_size(), 0.0f);
        int visit_total = 0;
        for (int visits : state.root->visits) visit_total += visits;
        if (state.episode_step < temperature_cutoff) {
            if (visit_total > 0) {
                for (int action = 0; action < game.action_size(); ++action) {
                    policy[action] = static_cast<float>(state.root->visits[action])
                        / static_cast<float>(visit_total);
                }
                std::discrete_distribution<int> distribution(
                    state.root->visits.begin(), state.root->visits.end()
                );
                return distribution(state.rng);
            }
            std::vector<float> uniform(game.action_size(), 0.0f);
            for (int action = 0; action < game.action_size(); ++action) {
                uniform[action] = state.root->valid[action]
                    ? 1.0f
                    : 0.0f;
            }
            std::discrete_distribution<int> distribution(
                uniform.begin(), uniform.end()
            );
            const int selected = distribution(state.rng);
            int legal_count = 0;
            for (int legal : state.root->valid) legal_count += legal;
            for (int action = 0; action < game.action_size(); ++action) {
                if (state.root->valid[action]) {
                    policy[action] = 1.0f / static_cast<float>(legal_count);
                }
            }
            return selected;
        }

        int selected = -1;
        int maximum = -1;
        for (int action = 0; action < game.action_size(); ++action) {
            if (state.root->valid[action] && state.root->visits[action] > maximum) {
                maximum = state.root->visits[action];
                selected = action;
            }
        }
        if (selected < 0) {
            throw std::runtime_error("No action available after Kalah search");
        }
        policy[selected] = 1.0f;
        return selected;
    }

    void finish_move(int index) {
        auto& state = slots[index];
        std::vector<float> policy;
        const int action = choose_action(state, policy);
        std::vector<float> board;
        board.reserve(game.board_size());
        for (int value : state.root->board) {
            board.push_back(static_cast<float>(value));
        }
        state.history_boards.push_back(std::move(board));
        state.history_policies.push_back(std::move(policy));
        state.history_players.push_back(state.current_player);

        auto next = game.next_state(
            state.absolute_board,
            state.current_player,
            action
        );
        state.absolute_board = std::move(next.first);
        state.current_player = next.second;
        state.episode_step += 1;
        const int result = game.absolute_result(state.absolute_board);
        if (result != 0) {
            Completed output;
            output.boards = std::move(state.history_boards);
            output.policies = std::move(state.history_policies);
            output.values.reserve(state.history_players.size());
            for (int player : state.history_players) {
                if (result == 2) output.values.push_back(0.0f);
                else output.values.push_back(
                    player == 1
                        ? static_cast<float>(result)
                        : static_cast<float>(-result)
                );
            }
            completed[state.serial] = std::move(output);

            int next_serial = -1;
            #pragma omp critical(mancala_selfplay_completion)
            {
                games_completed += 1;
                if (games_started < total_games_required) {
                    next_serial = games_started;
                    games_started += 1;
                }
            }
            if (next_serial >= 0) {
                initialize_slot(index, next_serial);
            } else {
                state.finished = true;
            }
            return;
        }

        auto child = state.root->children[action];
        if (!child) {
            child = std::make_shared<Node>(
                game.canonical(state.absolute_board, state.current_player)
            );
        }
        state.root = std::move(child);
        state.simulations_done = 0;
        state.root_noise_applied = false;
    }
};

class ParallelArena {
public:
    ParallelArena(
        int total_games,
        int simulations,
        int pits,
        float cpuct_base,
        float cpuct_init,
        int seed_base,
        int opening_random_moves
    ) : game(pits),
        num_games(total_games),
        num_simulations(simulations),
        c_base(cpuct_base),
        c_init(cpuct_init),
        opening_moves(opening_random_moves),
        base_seed(seed_base) {
        if (num_games <= 0 || num_games % 2 != 0) {
            throw std::invalid_argument("Arena requires a positive even game count");
        }
        if (num_simulations <= 0 || opening_moves < 0) {
            throw std::invalid_argument("Arena simulations/opening count is invalid");
        }
        states.resize(num_games);
        results.assign(num_games, 0);
        pending_model1.reserve(num_games / 2);
        pending_model2.reserve(num_games / 2);
        const int half = num_games / 2;
        for (int index = 0; index < num_games; ++index) {
            auto& state = states[index];
            state.rng.seed(base_seed + index % half);
            state.absolute_board = game.initial_board();
            state.current_player = 1;
            state.model_for_first = index < half ? 1 : 2;
            state.model_for_second = index < half ? 2 : 1;
            state.root = std::make_shared<Node>(state.absolute_board);
        }
    }

    bool is_finished() const { return games_completed >= num_games; }
    int get_completed_games() const { return games_completed; }

    py::array_t<float> get_states_to_evaluate(int model) {
        auto& pending = model == 1 ? pending_model1 : pending_model2;
        pending.clear();
        std::vector<int> needs(num_games, 0);

        #pragma omp parallel for
        for (int index = 0; index < num_games; ++index) {
            auto& state = states[index];
            if (state.finished || active_model(state) != model) continue;

            if (state.move_count < opening_moves && state.simulations_done == 0) {
                play_opening_move(index);
                continue;
            }
            if (state.simulations_done >= num_simulations) {
                finish_arena_move(index);
                if (state.finished) continue;
                // A normal move transfers control to the other model.  An
                // extra turn keeps the same model active.
                if (active_model(state) != model) continue;
            }
            if (advance_search(
                    game,
                    state.root,
                    state.path,
                    state.simulations_done,
                    num_simulations,
                    c_base,
                    c_init)) {
                needs[index] = 1;
            }
        }

        std::vector<float> flat;
        for (int index = 0; index < num_games; ++index) {
            if (!needs[index]) continue;
            pending.push_back(index);
            for (int value : states[index].path.nodes.back()->board) {
                flat.push_back(static_cast<float>(value));
            }
        }
        return board_batch_array(
            flat,
            static_cast<int>(pending.size()),
            game.board_size()
        );
    }

    void set_evaluations(
        int model,
        py::array_t<float> policies,
        py::array_t<float> values
    ) {
        auto& pending = model == 1 ? pending_model1 : pending_model2;
        auto policy_info = policies.request();
        auto value_info = values.request();
        if (policy_info.ndim != 2
                || policy_info.shape[0] != static_cast<py::ssize_t>(pending.size())
                || policy_info.shape[1] != game.action_size()) {
            throw std::invalid_argument("Arena policy batch has the wrong shape");
        }
        if (value_info.size != static_cast<py::ssize_t>(pending.size())) {
            throw std::invalid_argument("Arena value batch has the wrong shape");
        }
        const auto* policy = static_cast<const float*>(policy_info.ptr);
        const auto* value = static_cast<const float*>(value_info.ptr);
        for (int batch = 0; batch < static_cast<int>(pending.size()); ++batch) {
            auto& state = states[pending[batch]];
            expand_leaf(
                game,
                state.path,
                policy + batch * game.action_size(),
                value[batch]
            );
            state.simulations_done += 1;
        }
    }

    py::tuple get_results() const {
        return py::make_tuple(
            model1_wins_first,
            model2_wins_second,
            draws_first,
            model1_wins_second,
            model2_wins_first,
            draws_second
        );
    }

    py::array_t<int> get_game_results() const {
        py::array_t<int> output(num_games);
        std::copy(results.begin(), results.end(), output.mutable_data());
        return output;
    }

private:
    struct State {
        std::mt19937 rng;
        std::vector<int> absolute_board;
        int current_player = 1;
        int model_for_first = 1;
        int model_for_second = 2;
        std::shared_ptr<Node> root;
        SearchPath path;
        int simulations_done = 0;
        int move_count = 0;
        bool finished = false;
    };

    KalahGame game;
    int num_games;
    int num_simulations;
    float c_base;
    float c_init;
    int opening_moves;
    int base_seed;
    std::vector<State> states;
    std::vector<int> results;
    std::vector<int> pending_model1;
    std::vector<int> pending_model2;
    int games_completed = 0;
    int model1_wins_first = 0;
    int model2_wins_second = 0;
    int draws_first = 0;
    int model1_wins_second = 0;
    int model2_wins_first = 0;
    int draws_second = 0;

    int active_model(const State& state) const {
        return state.current_player == 1
            ? state.model_for_first
            : state.model_for_second;
    }

    void play_opening_move(int index) {
        auto& state = states[index];
        const auto valid = game.valid_moves(state.absolute_board, state.current_player);
        std::vector<int> actions;
        for (int action = 0; action < game.action_size(); ++action) {
            if (valid[action]) actions.push_back(action);
        }
        std::uniform_int_distribution<int> choice(
            0,
            static_cast<int>(actions.size()) - 1
        );
        const int action = actions[choice(state.rng)];
        auto next = game.next_state(
            state.absolute_board,
            state.current_player,
            action
        );
        state.absolute_board = std::move(next.first);
        state.current_player = next.second;
        state.move_count += 1;
        const int result = game.absolute_result(state.absolute_board);
        if (result != 0) {
            record_result(index, result);
        } else {
            state.root = std::make_shared<Node>(
                game.canonical(state.absolute_board, state.current_player)
            );
        }
    }

    void finish_arena_move(int index) {
        auto& state = states[index];
        int selected = -1;
        int maximum = -1;
        for (int action = 0; action < game.action_size(); ++action) {
            if (state.root->valid[action] && state.root->visits[action] > maximum) {
                maximum = state.root->visits[action];
                selected = action;
            }
        }
        if (selected < 0) {
            throw std::runtime_error("Arena search produced no legal action");
        }
        auto next = game.next_state(
            state.absolute_board,
            state.current_player,
            selected
        );
        state.absolute_board = std::move(next.first);
        state.current_player = next.second;
        state.move_count += 1;
        const int result = game.absolute_result(state.absolute_board);
        if (result != 0) {
            record_result(index, result);
            return;
        }
        // Evaluation matches the existing native Othello arena: every actual
        // move receives exactly the configured number of fresh simulations.
        state.root = std::make_shared<Node>(
            game.canonical(state.absolute_board, state.current_player)
        );
        state.simulations_done = 0;
    }

    void record_result(int index, int result) {
        auto& state = states[index];
        state.finished = true;
        results[index] = result;
        #pragma omp critical(mancala_arena_results)
        {
            games_completed += 1;
            if (state.model_for_first == 1) {
                if (result == 2) draws_first += 1;
                else if (result == 1) model1_wins_first += 1;
                else model2_wins_second += 1;
            } else {
                if (result == 2) draws_second += 1;
                else if (result == 1) model2_wins_first += 1;
                else model1_wins_second += 1;
            }
        }
    }
};

PYBIND11_MODULE(fast_mancala, module) {
    module.attr("source_sha256") = MANCALA_MCTS_SOURCE_SHA256;
#ifdef _OPENMP
    module.attr("openmp_enabled") = true;
    module.attr("openmp_max_threads") = omp_get_max_threads();
#else
    module.attr("openmp_enabled") = false;
    module.attr("openmp_max_threads") = 1;
#endif

    module.def("initial_board", [](int pits) {
        return KalahGame(pits).initial_board();
    });
    module.def("valid_moves", [](const std::vector<int>& board, int player, int pits) {
        return KalahGame(pits).valid_moves(board, player);
    });
    module.def("next_state", [](const std::vector<int>& board, int player, int action, int pits) {
        return KalahGame(pits).next_state(board, player, action);
    });
    module.def("game_ended", [](const std::vector<int>& board, int player, int pits) {
        return KalahGame(pits).game_ended(board, player);
    });
    module.def("canonical_form", [](const std::vector<int>& board, int player, int pits) {
        return KalahGame(pits).canonical(board, player);
    });

    py::class_<ParallelSelfPlay>(module, "ParallelSelfPlay")
        .def(py::init<int, int, int, int, float, float, float, float, int, int>(),
            py::arg("parallel_games"),
            py::arg("total_games"),
            py::arg("simulations"),
            py::arg("pits"),
            py::arg("cpuct_base"),
            py::arg("cpuct_init"),
            py::arg("dirichlet_total_concentration"),
            py::arg("dirichlet_epsilon"),
            py::arg("temperature_threshold"),
            py::arg("seed_base"))
        .def("get_states_to_evaluate", &ParallelSelfPlay::get_states_to_evaluate)
        .def("set_evaluations", &ParallelSelfPlay::set_evaluations)
        .def("is_finished", &ParallelSelfPlay::is_finished)
        .def("get_completed_games", &ParallelSelfPlay::get_completed_games)
        .def("get_evaluation_count", &ParallelSelfPlay::get_evaluation_count)
        .def("get_train_examples", &ParallelSelfPlay::get_train_examples);

    py::class_<ParallelArena>(module, "ParallelArena")
        .def(py::init<int, int, int, float, float, int, int>(),
            py::arg("total_games"),
            py::arg("simulations"),
            py::arg("pits"),
            py::arg("cpuct_base"),
            py::arg("cpuct_init"),
            py::arg("seed_base"),
            py::arg("opening_random_moves"))
        .def("get_states_to_evaluate", &ParallelArena::get_states_to_evaluate)
        .def("set_evaluations", &ParallelArena::set_evaluations)
        .def("is_finished", &ParallelArena::is_finished)
        .def("get_completed_games", &ParallelArena::get_completed_games)
        .def("get_results", &ParallelArena::get_results)
        .def("get_game_results", &ParallelArena::get_game_results);
}
