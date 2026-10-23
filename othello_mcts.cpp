#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <cmath>
#include <random>
#include <iostream>
#include <memory>
#include <algorithm>
#include <cassert>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

#ifndef OTHELLO_MCTS_SOURCE_SHA256
#define OTHELLO_MCTS_SOURCE_SHA256 "unknown"
#endif

// ---------------------------------------------------------
// Othello Game Logic (1D Array)
// ---------------------------------------------------------
class OthelloGame {
public:
    int n;
    OthelloGame(int size) : n(size) {}

    std::vector<int> getInitBoard() const {
        std::vector<int> board(n * n, 0);
        int half = n / 2;
        // Keep the native representation byte-for-byte consistent with
        // othello/OthelloLogic.py.  Player 1 occupies the off-diagonal pair.
        board[(half - 1) * n + (half - 1)] = -1;
        board[(half) * n + (half)] = -1;
        board[(half - 1) * n + (half)] = 1;
        board[(half) * n + (half - 1)] = 1;
        return board;
    }

    std::vector<int> getValidMoves(const std::vector<int>& board, int player) const {
        std::vector<int> valids(n * n + 1, 0);
        bool has_move = false;
        
        int directions[8][2] = {{-1,-1}, {-1,0}, {-1,1}, {0,-1}, {0,1}, {1,-1}, {1,0}, {1,1}};
        
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                if (board[r * n + c] != 0) continue;
                
                bool valid = false;
                for (auto& d : directions) {
                    int r_ = r + d[0];
                    int c_ = c + d[1];
                    int count = 0;
                    while (r_ >= 0 && r_ < n && c_ >= 0 && c_ < n && board[r_ * n + c_] == -player) {
                        r_ += d[0];
                        c_ += d[1];
                        count++;
                    }
                    if (count > 0 && r_ >= 0 && r_ < n && c_ >= 0 && c_ < n && board[r_ * n + c_] == player) {
                        valid = true;
                        break;
                    }
                }
                if (valid) {
                    valids[r * n + c] = 1;
                    has_move = true;
                }
            }
        }
        
        if (!has_move) {
            valids[n * n] = 1; // Pass move
        }
        return valids;
    }

    bool hasValidMove(const std::vector<int>& board, int player) const {
        const int directions[8][2] = {
            {-1,-1}, {-1,0}, {-1,1}, {0,-1},
            {0,1}, {1,-1}, {1,0}, {1,1}
        };
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                if (board[r * n + c] != 0) continue;
                for (const auto& d : directions) {
                    int r_ = r + d[0];
                    int c_ = c + d[1];
                    bool saw_opponent = false;
                    while (r_ >= 0 && r_ < n && c_ >= 0 && c_ < n
                            && board[r_ * n + c_] == -player) {
                        saw_opponent = true;
                        r_ += d[0];
                        c_ += d[1];
                    }
                    if (saw_opponent && r_ >= 0 && r_ < n && c_ >= 0 && c_ < n
                            && board[r_ * n + c_] == player) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    std::pair<std::vector<int>, int> getNextState(std::vector<int> board, int player, int action) const {
        if (action == n * n) {
            return {board, -player};
        }
        
        int r = action / n;
        int c = action % n;
        board[r * n + c] = player;
        
        int directions[8][2] = {{-1,-1}, {-1,0}, {-1,1}, {0,-1}, {0,1}, {1,-1}, {1,0}, {1,1}};
        for (auto& d : directions) {
            int r_ = r + d[0];
            int c_ = c + d[1];
            int count = 0;
            while (r_ >= 0 && r_ < n && c_ >= 0 && c_ < n && board[r_ * n + c_] == -player) {
                r_ += d[0];
                c_ += d[1];
                count++;
            }
            if (count > 0 && r_ >= 0 && r_ < n && c_ >= 0 && c_ < n && board[r_ * n + c_] == player) {
                // flip
                int flip_r = r + d[0];
                int flip_c = c + d[1];
                while (flip_r != r_ || flip_c != c_) {
                    board[flip_r * n + flip_c] = player;
                    flip_r += d[0];
                    flip_c += d[1];
                }
            }
        }
        return {board, -player};
    }

    int getGameEnded(const std::vector<int>& board, int player) const {
        if (hasValidMove(board, 1) || hasValidMove(board, -1)) {
            return 0;
        }
        int p1 = 0, p2 = 0;
        for (int x : board) {
            if (x == 1) p1++;
            else if (x == -1) p2++;
        }
        if (p1 > p2) return (player == 1) ? 1 : -1;
        if (p2 > p1) return (player == -1) ? 1 : -1;
        return 2;
    }
    
    std::vector<int> getCanonicalForm(const std::vector<int>& board, int player) const {
        std::vector<int> res(board.size());
        for (size_t i = 0; i < board.size(); ++i) {
            res[i] = board[i] * player;
        }
        return res;
    }
};


// ---------------------------------------------------------
// MCTS Node & Parallel Engine
// ---------------------------------------------------------

struct Node {
    std::vector<int> board; // Canonical board state
    std::vector<int> valids;
    bool is_expanded = false;
    float v = 0.0f;
    bool is_terminal = false;
    
    std::vector<float> P;
    std::vector<float> Q;
    std::vector<int> N;
    std::vector<std::shared_ptr<Node>> children;
    
    Node(const std::vector<int>& b) : board(b) {}
};

class ParallelSelfPlay {
private:
    int num_games;
    int num_sims;
    int board_size;
    float cpuct_base = 1.25f;
    float cpuct_init = 19652.0f;
    float dirichlet_total_concentration = 10.0f;
    float dirichlet_epsilon = 0.25f;
    int temp_threshold = 4;
    int seed_base = 42;
    
    OthelloGame game;
    
    // For each game slot
    struct GameState {
        std::mt19937 rng;
        int game_serial = -1;

        std::vector<int> current_board;
        int current_player;
        int episode_step;
        std::shared_ptr<Node> root;
        std::vector<std::shared_ptr<Node>> search_path; // used during MCTS simulation
        std::vector<int> search_actions;
        
        // Data for training
        std::vector<std::vector<int>> history_boards;
        std::vector<std::vector<float>> history_pis;
        std::vector<int> history_players;
        
        int sims_done = 0;
        bool is_finished = false;
        bool root_noise_applied = false;
    };
    
    std::vector<GameState> games;
    std::vector<int> need_eval_indices; 
    int total_games_to_play;
    int total_games_completed = 0;
    int games_started = 0;
    
    
    
    struct CompletedGame {
        std::vector<std::vector<float>> boards;
        std::vector<std::vector<float>> policies;
        std::vector<float> values;
    };
    // Pre-sized and indexed by game serial.  This makes the returned training
    // order deterministic even when OpenMP finishes games in a different order.
    std::vector<CompletedGame> completed_examples;

public:
    // cpuct_init_val: scales exploration (小さいゲームには小さい値を)
    // dir_total_concentration: alpha = concentration / legal action count
    // temp_thresh: この手数以降は確定的に最善手を選ぶ
    ParallelSelfPlay(int num_games_parallel, int total_games, int sims, int size,
                     float cpuct_init_val = 19652.0f,
                     float dir_total_concentration = 10.0f,
                     float dir_epsilon = 0.25f,
                     int temp_thresh = 4,
                     int seed_base_val = 42)
        : num_games(std::min(num_games_parallel, total_games)), total_games_to_play(total_games), 
          num_sims(sims), board_size(size), game(size), 
          cpuct_init(cpuct_init_val),
          dirichlet_total_concentration(dir_total_concentration),
          dirichlet_epsilon(dir_epsilon),
          temp_threshold(temp_thresh),
          seed_base(seed_base_val) {
          
        if (num_games_parallel <= 0 || total_games <= 0) {
            throw std::invalid_argument("ParallelSelfPlay game counts must be positive");
        }
        games.resize(num_games);
        need_eval_indices.reserve(num_games);
        completed_examples.resize(total_games_to_play);
        for (int i = 0; i < num_games; ++i) {
            init_game(i, i);
        }
        games_started = num_games;
    }
    
    void init_game(int i, int game_serial) {
        games[i].rng.seed(seed_base + game_serial);
        games[i].game_serial = game_serial;
        games[i].current_board = game.getInitBoard();
        games[i].current_player = 1;
        games[i].episode_step = 0;
        games[i].root = std::make_shared<Node>(game.getCanonicalForm(games[i].current_board, 1));
        games[i].search_path.clear();
        games[i].search_actions.clear();
        games[i].search_path.reserve(board_size * board_size + 2);
        games[i].search_actions.reserve(board_size * board_size + 1);
        games[i].history_boards.clear();
        games[i].history_pis.clear();
        games[i].history_players.clear();
        games[i].history_boards.reserve(board_size * board_size + 2);
        games[i].history_pis.reserve(board_size * board_size + 2);
        games[i].history_players.reserve(board_size * board_size + 2);
        games[i].sims_done = 0;
        games[i].is_finished = false;
        games[i].root_noise_applied = false;
    }

    void apply_root_noise(GameState& state) {
        auto root = state.root;
        int valid_count = 0;
        for (int valid : root->valids) valid_count += valid;
        if (valid_count <= 0) return;
        float alpha = dirichlet_total_concentration / valid_count;
        std::gamma_distribution<float> gamma(alpha, 1.0f);
        std::vector<float> noise(root->P.size(), 0.0f);
        float sum_noise = 0.0f;
        for (size_t action = 0; action < root->P.size(); ++action) {
            if (root->valids[action]) {
                noise[action] = gamma(state.rng);
                sum_noise += noise[action];
            }
        }
        if (sum_noise <= 0.0f) return;
        for (size_t action = 0; action < root->P.size(); ++action) {
            if (root->valids[action]) {
                root->P[action] =
                    (1.0f - dirichlet_epsilon) * root->P[action]
                    + dirichlet_epsilon * noise[action] / sum_noise;
            }
        }
        state.root_noise_applied = true;
    }
    
    bool is_finished() {
        return total_games_completed >= total_games_to_play;
    }

    int get_completed_games() const {
        return total_games_completed;
    }

    // Step 1: Advance all active games' MCTS until they hit an unexpanded node
    // Returns flattened numpy array of shape (N, 1, size, size)
    py::array_t<float> get_states_to_evaluate() {
        need_eval_indices.clear();
        std::vector<float> flat_boards;
        flat_boards.reserve(num_games * board_size * board_size);
        
        std::vector<int> local_needs(num_games, 0);
        #pragma omp parallel for
        for (int i = 0; i < num_games; ++i) {
            if (games[i].is_finished) continue;
            
            // If MCTS is done for this step, pick action and advance root
            if (games[i].sims_done >= num_sims) {
                // Select move based on N
                int action_size = board_size * board_size + 1;
                std::vector<float> pi(action_size, 0.0f);
                int sum_N = 0;
                for (int a = 0; a < action_size; ++a) {
                    sum_N += games[i].root->N[a];
                }
                
                int best_action = -1;
                if (games[i].episode_step < temp_threshold) {
                    // Temperature = 1 (proportional to N)
                    std::discrete_distribution<int> dist(games[i].root->N.begin(), games[i].root->N.end());
                    best_action = dist(games[i].rng);
                    for (int a = 0; a < action_size; ++a) {
                        pi[a] = (float)games[i].root->N[a] / sum_N;
                    }
                } else {
                    // Temperature = 0 (max N)
                    int max_N = -1;
                    for (int a = 0; a < action_size; ++a) {
                        if (games[i].root->valids[a] && games[i].root->N[a] > max_N) {
                            max_N = games[i].root->N[a];
                            best_action = a;
                        }
                    }
                    pi[best_action] = 1.0f;
                }
                
                // Store training example
                games[i].history_boards.push_back(games[i].root->board);
                games[i].history_pis.push_back(pi);
                games[i].history_players.push_back(games[i].current_player);
                
                // Advance game state
                auto next_state = game.getNextState(games[i].current_board, games[i].current_player, best_action);
                games[i].current_board = next_state.first;
                games[i].current_player = next_state.second;
                games[i].episode_step++;
                
                int result = game.getGameEnded(games[i].current_board, 1);
                if (result != 0) {
                    // AlphaZero標準の報酬: 勝ち=+1, 負け=-1, 引き分け=0
                    int reward = 0;
                    if (result == 1) reward = 1;
                    else if (result == -1) reward = -1;
                    
                    CompletedGame completed;
                    completed.boards.reserve(games[i].history_boards.size());
                    completed.policies.reserve(games[i].history_pis.size());
                    completed.values.reserve(games[i].history_boards.size());
                    for (size_t t = 0; t < games[i].history_boards.size(); ++t) {
                        std::vector<float> board;
                        board.reserve(games[i].history_boards[t].size());
                        for (int value : games[i].history_boards[t]) {
                            board.push_back(static_cast<float>(value));
                        }
                        completed.boards.push_back(std::move(board));
                        completed.policies.push_back(games[i].history_pis[t]);
                        float value = (games[i].history_players[t] == 1)
                            ? static_cast<float>(reward)
                            : static_cast<float>(-reward);
                        completed.values.push_back(value);
                    }
                    completed_examples[games[i].game_serial] = std::move(completed);

                    bool restart_game = false;
                    int next_game_serial = -1;
                    #pragma omp critical(selfplay_completion)
                    {
                        total_games_completed++;
                        if (games_started < total_games_to_play) {
                            next_game_serial = games_started++;
                            restart_game = true;
                        }
                    }
                    if (restart_game) {
                        init_game(i, next_game_serial);
                    } else {
                        games[i].is_finished = true;
                        continue;
                    }
                } else {
                    // Update root to the chosen child
                    games[i].root = games[i].root->children[best_action];
                    if (!games[i].root) {
                        games[i].root = std::make_shared<Node>(game.getCanonicalForm(games[i].current_board, games[i].current_player));
                    }
                    games[i].sims_done = 0;
                    games[i].root_noise_applied = false;
                }
            }

            // AlphaZero applies fresh Dirichlet noise at the root of every
            // move.  A reused child may already be expanded, so it must be
            // handled here rather than only during first expansion.
            if (games[i].sims_done == 0 && games[i].root->is_expanded
                    && !games[i].root_noise_applied) {
                apply_root_noise(games[i]);
            }
            
            // Advance MCTS Simulation
            while (games[i].sims_done < num_sims) {
                games[i].search_path.clear();
                games[i].search_actions.clear();
                std::shared_ptr<Node> curr = games[i].root;
                games[i].search_path.push_back(curr);
                
                int cur_player = games[i].current_player; // not real, just for canonical
                
                bool hit_unexpanded = false;
                
                while (curr->is_expanded) {
                    // Select
                    int best_act = -1;
                    float cur_best = -1e9;
                    int action_size = board_size * board_size + 1;
                    
                    int total_Ns = 0;
                    for (int N : curr->N) total_Ns += N;
                    
                    float cpuct_dynamic = cpuct_base + std::log((total_Ns + cpuct_init + 1) / cpuct_init);
                    
                    for (int a = 0; a < action_size; ++a) {
                        if (curr->valids[a]) {
                            float u;
                            if (curr->N[a] > 0) {
                                u = curr->Q[a] + cpuct_dynamic * curr->P[a] * std::sqrt((float)total_Ns) / (1 + curr->N[a]);
                            } else {
                                u = cpuct_dynamic * curr->P[a] * std::sqrt((float)total_Ns + 1e-8f);
                            }
                            if (u > cur_best) {
                                cur_best = u;
                                best_act = a;
                            }
                        }
                    }
                    
                    if (!curr->children[best_act]) {
                        // Create node
                        // Note: we need the true board state here.
                        // Actually in true MCTS we maintain the board state down the path
                        // For simplicity, we just calculate it from canonical
                        // Wait, canonical next state needs careful tracking.
                        // It's easier to compute next state on the fly.
                        
                        // BUT wait, we need to track player. 
                        // Canonical form makes it always player 1's perspective.
                        // So next state from Canonical is:
                        auto nxt = game.getNextState(curr->board, 1, best_act);
                        auto canon = game.getCanonicalForm(nxt.first, nxt.second);
                        curr->children[best_act] = std::make_shared<Node>(canon);
                    }
                    games[i].search_actions.push_back(best_act);
                    curr = curr->children[best_act];
                    games[i].search_path.push_back(curr);
                    
                    // Check terminal
                    int r = game.getGameEnded(curr->board, 1); // since it's canonical, player is 1
                    if (r != 0) {
                        curr->is_terminal = true;
                        curr->v = (r == 1) ? 1.0f : ((r == -1) ? -1.0f : 0.0f);
                        break;
                    }
                }
                
                if (curr->is_terminal) {
                    // Backpropagate terminal value
                    float v = -curr->v;
                    for (int step = (int)games[i].search_path.size() - 2; step >= 0; --step) {
                        auto p = games[i].search_path[step];
                        int action = games[i].search_actions[step];
                        p->Q[action] = (p->N[action] * p->Q[action] + v) / (p->N[action] + 1);
                        p->N[action]++;
                        v = -v;
                    }
                    games[i].sims_done++;
                    continue; // loop again
                } else {
                    // Hit unexpanded node. Need neural net eval.
                    local_needs[i] = 1;
                    break; // Break out of simulation loop to get python eval
                }
            }
        }
        
        for (int i = 0; i < num_games; ++i) {
            if (local_needs[i]) {
                need_eval_indices.push_back(i);
                for (int x : games[i].search_path.back()->board) flat_boards.push_back((float)x);
            }
        }

        // Return to python for evaluation
        int N = static_cast<int>(need_eval_indices.size());
        return py::array_t<float>({N, 1, board_size, board_size}, flat_boards.data());
    }

    // Step 2: Receive evaluations and backpropagate
    void set_evaluations(py::array_t<float> pis, py::array_t<float> vs) {
        auto pi_buf = pis.request();
        auto v_buf = vs.request();
        float* pi_ptr = (float*)pi_buf.ptr;
        float* v_ptr = (float*)v_buf.ptr;
        
        int action_size = board_size * board_size + 1;
        
        for (size_t idx = 0; idx < need_eval_indices.size(); ++idx) {
            int game_i = need_eval_indices[idx];
            auto curr = games[game_i].search_path.back();
            
            curr->is_expanded = true;
            curr->valids = game.getValidMoves(curr->board, 1); // Canonical
            curr->P.resize(action_size);
            curr->Q.resize(action_size, 0.0f);
            curr->N.resize(action_size, 0);
            curr->children.resize(action_size, nullptr);
            
            float sum_P = 0.0f;
            for (int a = 0; a < action_size; ++a) {
                curr->P[a] = pi_ptr[idx * action_size + a] * curr->valids[a];
                sum_P += curr->P[a];
            }
            if (sum_P > 0) {
                for (int a = 0; a < action_size; ++a) curr->P[a] /= sum_P;
            } else {
                // All valid moves masked (fallback)
                int v_count = 0;
                for (int a = 0; a < action_size; ++a) if (curr->valids[a]) v_count++;
                for (int a = 0; a < action_size; ++a) {
                    if (curr->valids[a]) curr->P[a] = 1.0f / v_count;
                }
            }
            
            // Newly expanded roots receive the same per-move noise rule as
            // roots that were expanded while they were children.
            if (games[game_i].search_path.size() == 1
                    && !games[game_i].root_noise_applied) {
                apply_root_noise(games[game_i]);
            }
            
            float v = v_ptr[idx];
            v = -v; // from the opponent's perspective
            
            for (int step = (int)games[game_i].search_path.size() - 2; step >= 0; --step) {
                auto p = games[game_i].search_path[step];
                int action = games[game_i].search_actions[step];
                p->Q[action] = (p->N[action] * p->Q[action] + v) / (p->N[action] + 1);
                p->N[action]++;
                v = -v;
            }
            
            games[game_i].sims_done++;
        }
    }

    py::tuple get_train_examples() {
        std::vector<float> fb;
        std::vector<float> fp;
        std::vector<float> values;
        size_t example_count = 0;
        for (const auto& completed : completed_examples) {
            example_count += completed.boards.size();
        }
        const int a_size = board_size * board_size + 1;
        fb.reserve(example_count * board_size * board_size);
        fp.reserve(example_count * a_size);
        values.reserve(example_count);
        for (const auto& completed : completed_examples) {
            for (size_t index = 0; index < completed.boards.size(); ++index) {
                fb.insert(fb.end(), completed.boards[index].begin(), completed.boards[index].end());
                fp.insert(fp.end(), completed.policies[index].begin(), completed.policies[index].end());
                values.push_back(completed.values[index]);
            }
        }

        int N = static_cast<int>(example_count);
        
        py::array_t<float> py_boards({N, board_size, board_size}, fb.data());
        py::array_t<float> py_pis({N, a_size}, fp.data());
        py::array_t<float> py_vs({N}, values.data());
        
        return py::make_tuple(py_boards, py_pis, py_vs);
    }
};








class ParallelArena {
private:
    int num_games;
    int num_sims;
    int board_size;
    float cpuct_base = 1.25f;
    float cpuct_init = 19652.0f;
    int seed_base = 4242;
    int opening_random_moves = 4;
    
    OthelloGame game;
    
    struct GameState {
        std::mt19937 rng;

        std::vector<int> current_board;
        int current_player;
        int model_for_p1;
        int model_for_p2;
        
        std::shared_ptr<Node> root;
        std::vector<std::shared_ptr<Node>> search_path;
        std::vector<int> search_actions;
        
        int sims_done = 0;
        bool is_finished = false;
        int move_count = 0;
    };
    
    std::vector<GameState> games;
    std::vector<int> game_results;
    std::vector<int> need_eval_model1;
    std::vector<int> need_eval_model2;
    int total_games_completed = 0;
    int m1_wins_first = 0;
    int m2_wins_second = 0;
    int draws_first = 0;
    
    int m1_wins_second = 0;
    int m2_wins_first = 0;
    int draws_second = 0;

public:
    ParallelArena(int num_games_total, int sims, int size,
                  float cpuct_init_val = 19652.0f,
                  int seed_base_val = 4242,
                  int opening_random_moves_val = 4)
        : num_games(num_games_total), num_sims(sims), board_size(size), game(size),
          cpuct_init(cpuct_init_val), seed_base(seed_base_val),
          opening_random_moves(opening_random_moves_val) {
        if (num_games % 2 != 0) {
            throw std::invalid_argument("ParallelArena requires an even number of paired games");
        }
        
        games.resize(num_games);
        game_results.resize(num_games, 0);
        need_eval_model1.reserve(num_games);
        need_eval_model2.reserve(num_games);
        for (int i = 0; i < num_games; ++i) {
            int paired_index = i % std::max(1, num_games / 2);
            games[i].rng.seed(seed_base + paired_index);
            games[i].current_board = game.getInitBoard();
            games[i].current_player = 1;
            if (i < num_games / 2) {
                games[i].model_for_p1 = 1;
                games[i].model_for_p2 = 2;
            } else {
                games[i].model_for_p1 = 2;
                games[i].model_for_p2 = 1;
            }
            games[i].root = std::make_shared<Node>(game.getCanonicalForm(games[i].current_board, 1));
            games[i].search_path.reserve(board_size * board_size + 2);
            games[i].search_actions.reserve(board_size * board_size + 1);
            games[i].sims_done = 0;
            games[i].is_finished = false;
            games[i].move_count = 0;
        }
    }

    void record_result(int game_index, int result) {
        games[game_index].is_finished = true;
        game_results[game_index] = result;
        #pragma omp critical(arena_results)
        {
            total_games_completed++;
            if (games[game_index].model_for_p1 == 1) {
                if (result == 2) draws_first++;
                else if (result == 1) m1_wins_first++;
                else if (result == -1) m2_wins_second++;
            } else {
                if (result == 2) draws_second++;
                else if (result == 1) m2_wins_first++;
                else if (result == -1) m1_wins_second++;
            }
        }
    }
    
    bool is_finished() {
        return total_games_completed >= num_games;
    }

    int get_completed_games() const {
        return total_games_completed;
    }
    
    py::array_t<float> get_states_to_evaluate(int player_model) {
        std::vector<int>& need_eval = (player_model == 1) ? need_eval_model1 : need_eval_model2;
        need_eval.clear();
        std::vector<float> flat_boards;
        flat_boards.reserve(num_games * board_size * board_size);
        
        std::vector<int> local_needs(num_games, 0);
        #pragma omp parallel for
        for (int i = 0; i < num_games; ++i) {
            if (games[i].is_finished) continue;
            
            int active_model = (games[i].current_player == 1) ? games[i].model_for_p1 : games[i].model_for_p2;
            if (active_model != player_model) continue;

            // Paired, model-independent random openings.  Game i and its
            // side-swapped partner use the same seed and therefore the exact
            // same opening position before deterministic evaluation begins.
            if (games[i].move_count < opening_random_moves && games[i].sims_done == 0) {
                auto valids = game.getValidMoves(games[i].current_board, games[i].current_player);
                std::vector<int> valid_actions;
                for (int action = 0; action < (int)valids.size(); ++action) {
                    if (valids[action]) valid_actions.push_back(action);
                }
                std::uniform_int_distribution<int> opening_choice(0, (int)valid_actions.size() - 1);
                int action = valid_actions[opening_choice(games[i].rng)];
                auto next = game.getNextState(games[i].current_board, games[i].current_player, action);
                games[i].current_board = next.first;
                games[i].current_player = next.second;
                games[i].move_count++;
                int result = game.getGameEnded(games[i].current_board, 1);
                if (result != 0) {
                    record_result(i, result);
                } else {
                    games[i].root = std::make_shared<Node>(
                        game.getCanonicalForm(games[i].current_board, games[i].current_player)
                    );
                }
                continue;
            }
            
            if (games[i].sims_done >= num_sims) {
                int best_action = -1;
                int action_size = board_size * board_size + 1;
                
                // Evaluation uses temperature 0 after the paired opening.
                int max_N = -1;
                for (int a = 0; a < action_size; ++a) {
                    if (games[i].root->valids[a] && games[i].root->N[a] > max_N) {
                        max_N = games[i].root->N[a];
                        best_action = a;
                    }
                }
                games[i].move_count++;
                
                auto nxt = game.getNextState(games[i].current_board, games[i].current_player, best_action);
                games[i].current_board = nxt.first;
                games[i].current_player = nxt.second;
                
                int r = game.getGameEnded(games[i].current_board, 1);
                if (r != 0) {
                    record_result(i, r);
                    continue; 
                }
                
                games[i].root = std::make_shared<Node>(game.getCanonicalForm(games[i].current_board, games[i].current_player));
                games[i].sims_done = 0;
            }
            
            while (games[i].sims_done < num_sims && !games[i].is_finished) {
                games[i].search_path.clear();
                games[i].search_actions.clear();
                std::shared_ptr<Node> curr = games[i].root;
                games[i].search_path.push_back(curr);
                
                while (curr->is_expanded) {
                    int best_act = -1;
                    float cur_best = -1e9;
                    int action_size = board_size * board_size + 1;
                    int total_Ns = 0;
                    for (int N : curr->N) total_Ns += N;
                    
                    float cpuct_dynamic = cpuct_base + std::log((total_Ns + cpuct_init + 1) / cpuct_init);
                    
                    for (int a = 0; a < action_size; ++a) {
                        if (curr->valids[a]) {
                            float u;
                            if (curr->N[a] > 0) {
                                u = curr->Q[a] + cpuct_dynamic * curr->P[a] * std::sqrt((float)total_Ns) / (1 + curr->N[a]);
                            } else {
                                u = cpuct_dynamic * curr->P[a] * std::sqrt((float)total_Ns + 1e-8f);
                            }
                            if (u > cur_best) {
                                cur_best = u;
                                best_act = a;
                            }
                        }
                    }
                    
                    if (!curr->children[best_act]) {
                        auto nxt = game.getNextState(curr->board, 1, best_act);
                        auto canon = game.getCanonicalForm(nxt.first, nxt.second);
                        curr->children[best_act] = std::make_shared<Node>(canon);
                    }
                    games[i].search_actions.push_back(best_act);
                    curr = curr->children[best_act];
                    games[i].search_path.push_back(curr);
                    
                    int r = game.getGameEnded(curr->board, 1);
                    if (r != 0) {
                        curr->is_terminal = true;
                        curr->v = (r == 1) ? 1.0f : ((r == -1) ? -1.0f : 0.0f);
                        break;
                    }
                }
                
                if (curr->is_terminal) {
                    float v = -curr->v;
                    for (int step = (int)games[i].search_path.size() - 2; step >= 0; --step) {
                        auto p = games[i].search_path[step];
                        int action = games[i].search_actions[step];
                        p->Q[action] = (p->N[action] * p->Q[action] + v) / (p->N[action] + 1);
                        p->N[action]++;
                        v = -v;
                    }
                    games[i].sims_done++;
                } else {
                    local_needs[i] = 1;
                    break;
                }
            }
        }
        
        for (int i = 0; i < num_games; ++i) {
            if (local_needs[i]) {
                need_eval.push_back(i);
                for (int x : games[i].search_path.back()->board) flat_boards.push_back((float)x);
            }
        }
        
        int N = static_cast<int>(need_eval.size());
        return py::array_t<float>({N, 1, board_size, board_size}, flat_boards.data());
    }
    
    void set_evaluations(int player_model, py::array_t<float> pis, py::array_t<float> vs) {
        std::vector<int>& need_eval = (player_model == 1) ? need_eval_model1 : need_eval_model2;
        auto pi_buf = pis.request();
        auto v_buf = vs.request();
        float* pi_ptr = (float*)pi_buf.ptr;
        float* v_ptr = (float*)v_buf.ptr;
        int action_size = board_size * board_size + 1;
        
        for (size_t idx = 0; idx < need_eval.size(); ++idx) {
            int game_i = need_eval[idx];
            auto curr = games[game_i].search_path.back();
            curr->is_expanded = true;
            curr->valids = game.getValidMoves(curr->board, 1);
            curr->P.resize(action_size);
            curr->Q.resize(action_size, 0.0f);
            curr->N.resize(action_size, 0);
            curr->children.resize(action_size, nullptr);
            
            float sum_P = 0.0f;
            for (int a = 0; a < action_size; ++a) {
                curr->P[a] = pi_ptr[idx * action_size + a] * curr->valids[a];
                sum_P += curr->P[a];
            }
            if (sum_P > 0) {
                for (int a = 0; a < action_size; ++a) curr->P[a] /= sum_P;
            } else {
                int v_count = 0;
                for (int a = 0; a < action_size; ++a) if (curr->valids[a]) v_count++;
                for (int a = 0; a < action_size; ++a) if (curr->valids[a]) curr->P[a] = 1.0f / v_count;
            }
            
            float v = -v_ptr[idx];
            for (int step = (int)games[game_i].search_path.size() - 2; step >= 0; --step) {
                auto p = games[game_i].search_path[step];
                int action = games[game_i].search_actions[step];
                p->Q[action] = (p->N[action] * p->Q[action] + v) / (p->N[action] + 1);
                p->N[action]++;
                v = -v;
            }
            games[game_i].sims_done++;
        }
    }
    
    py::tuple get_results() {
        return py::make_tuple(m1_wins_first, m2_wins_second, draws_first, m1_wins_second, m2_wins_first, draws_second);
    }

    py::array_t<int> get_game_results() {
        return py::array_t<int>({num_games}, game_results.data());
    }
};

PYBIND11_MODULE(fast_mcts, m) {
    m.attr("source_sha256") = OTHELLO_MCTS_SOURCE_SHA256;
#ifdef _OPENMP
    m.attr("openmp_enabled") = true;
    m.attr("openmp_max_threads") = omp_get_max_threads();
#else
    m.attr("openmp_enabled") = false;
    m.attr("openmp_max_threads") = 1;
#endif
    py::class_<ParallelSelfPlay>(m, "ParallelSelfPlay")
        .def(py::init<int, int, int, int, float, float, float, int, int>(),
             py::arg("num_games_parallel"),
             py::arg("total_games"),
             py::arg("sims"),
             py::arg("size"),
             py::arg("cpuct_init_val") = 19652.0f,
             py::arg("dir_total_concentration") = 10.0f,
             py::arg("dir_epsilon") = 0.25f,
             py::arg("temp_thresh") = 4,
             py::arg("seed_base") = 42)
        .def("get_states_to_evaluate", &ParallelSelfPlay::get_states_to_evaluate)
        .def("set_evaluations", &ParallelSelfPlay::set_evaluations)
        .def("is_finished", &ParallelSelfPlay::is_finished)
        .def("get_completed_games", &ParallelSelfPlay::get_completed_games)
        .def("get_train_examples", &ParallelSelfPlay::get_train_examples);

    py::class_<ParallelArena>(m, "ParallelArena")
        .def(py::init<int, int, int, float, int, int>(),
             py::arg("num_games_total"),
             py::arg("sims"),
             py::arg("size"),
             py::arg("cpuct_init_val") = 19652.0f,
             py::arg("seed_base") = 4242,
             py::arg("opening_random_moves") = 4)
        .def("is_finished", &ParallelArena::is_finished)
        .def("get_completed_games", &ParallelArena::get_completed_games)
        .def("get_states_to_evaluate", &ParallelArena::get_states_to_evaluate)
        .def("set_evaluations", &ParallelArena::set_evaluations)
        .def("get_results", &ParallelArena::get_results)
        .def("get_game_results", &ParallelArena::get_game_results);
}
