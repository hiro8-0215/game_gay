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

namespace py = pybind11;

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
        board[(half - 1) * n + (half - 1)] = 1; // White
        board[(half) * n + (half)] = 1;
        board[(half - 1) * n + (half)] = -1; // Black (Player 1)
        board[(half) * n + (half - 1)] = -1;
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
        auto v1 = getValidMoves(board, 1);
        auto v2 = getValidMoves(board, -1);
        
        if (v1[n*n] == 1 && v2[n*n] == 1) {
            int p1 = 0, p2 = 0;
            for (int x : board) {
                if (x == 1) p1++;
                else if (x == -1) p2++;
            }
            if (p1 > p2) return (player == 1) ? 1 : -1;
            if (p2 > p1) return (player == -1) ? 1 : -1;
            return 2; // draw (handled as a small positive number later, or 0)
        }
        return 0; // not ended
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
    float cpuct_init = 100.0f;      // Configurable via constructor
    float dirichlet_alpha = 1.0f;   // Configurable via constructor
    float dirichlet_epsilon = 0.25f;
    int temp_threshold = 4;
    
    OthelloGame game;
    
    // For each game slot
    struct GameState {
        std::mt19937 rng;

        std::vector<int> current_board;
        int current_player;
        int episode_step;
        std::shared_ptr<Node> root;
        std::vector<std::shared_ptr<Node>> search_path; // used during MCTS simulation
        
        // Data for training
        std::vector<std::vector<int>> history_boards;
        std::vector<std::vector<float>> history_pis;
        std::vector<int> history_players;
        
        int sims_done = 0;
        bool is_finished = false;
    };
    
    std::vector<GameState> games;
    std::vector<int> need_eval_indices; 
    int total_games_to_play;
    int total_games_completed = 0;
    
    
    
    // Training Examples to return
    std::vector<std::vector<float>> train_boards; // flattened
    std::vector<std::vector<float>> train_pis;
    std::vector<float> train_vs;

public:
    // cpuct_init_val: scales exploration (小さいゲームには小さい値を)
    // dir_alpha: Dirichlet noise alpha (合法手が少ないほど大きく)
    // temp_thresh: この手数以降は確定的に最善手を選ぶ
    ParallelSelfPlay(int num_games_parallel, int total_games, int sims, int size,
                     float cpuct_init_val = 100.0f, float dir_alpha = 1.0f, int temp_thresh = 4)
        : num_games(num_games_parallel), total_games_to_play(total_games), 
          num_sims(sims), board_size(size), game(size), 
          cpuct_init(cpuct_init_val), dirichlet_alpha(dir_alpha), temp_threshold(temp_thresh) {
          
        games.resize(num_games);
        for (int i = 0; i < num_games; ++i) {
            init_game(i);
        }
    }
    
    void init_game(int i) {
        games[i].rng.seed(42 + i);
        games[i].current_board = game.getInitBoard();
        games[i].current_player = 1;
        games[i].episode_step = 0;
        games[i].root = std::make_shared<Node>(game.getCanonicalForm(games[i].current_board, 1));
        games[i].history_boards.clear();
        games[i].history_pis.clear();
        games[i].history_players.clear();
        games[i].sims_done = 0;
        games[i].is_finished = false;
    }
    
    bool is_finished() {
        return total_games_completed >= total_games_to_play;
    }

    // Step 1: Advance all active games' MCTS until they hit an unexpanded node
    // Returns flattened numpy array of shape (N, 1, size, size)
    py::array_t<float> get_states_to_evaluate() {
        need_eval_indices.clear();
        std::vector<float> flat_boards;
        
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
                        if (games[i].root->N[a] > max_N) {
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
                    
                    #pragma omp critical
                    {
                    for (size_t t = 0; t < games[i].history_boards.size(); ++t) {
                        std::vector<float> fb(games[i].history_boards[t].begin(), games[i].history_boards[t].end());
                        train_boards.push_back(fb);
                        train_pis.push_back(games[i].history_pis[t]);
                        float v = (games[i].history_players[t] == 1) ? (float)reward : (float)-reward;
                        train_vs.push_back(v);
                    }
                    }
                    
                    #pragma omp atomic
                    total_games_completed++;
                    if (total_games_completed < total_games_to_play) {
                        init_game(i); // restart a new game in this slot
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
                }
            }
            
            // Advance MCTS Simulation
            while (games[i].sims_done < num_sims) {
                games[i].search_path.clear();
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
                        auto child = games[i].search_path[step+1];
                        int action = -1;
                        for (size_t a = 0; a < p->children.size(); ++a) {
                            if (p->children[a] == child) { action = a; break; }
                        }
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
        int N = need_eval_indices.size();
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
            
            // Add Dirichlet Noise if this is the root node
            if (games[game_i].search_path.size() == 1) {
                std::gamma_distribution<float> gamma(dirichlet_alpha, 1.0f);
                float sum_noise = 0.0f;
                std::vector<float> noise(action_size, 0.0f);
                for(int a=0; a<action_size; ++a) {
                    if(curr->valids[a]) {
                        noise[a] = gamma(games[game_i].rng);
                        sum_noise += noise[a];
                    }
                }
                for(int a=0; a<action_size; ++a) {
                    if(curr->valids[a]) {
                        curr->P[a] = (1 - dirichlet_epsilon) * curr->P[a] + dirichlet_epsilon * (noise[a] / sum_noise);
                    }
                }
            }
            
            float v = v_ptr[idx];
            v = -v; // from the opponent's perspective
            
            for (int step = (int)games[game_i].search_path.size() - 2; step >= 0; --step) {
                auto p = games[game_i].search_path[step];
                auto child = games[game_i].search_path[step+1];
                int action = -1;
                for (size_t a = 0; a < p->children.size(); ++a) {
                    if (p->children[a] == child) { action = a; break; }
                }
                p->Q[action] = (p->N[action] * p->Q[action] + v) / (p->N[action] + 1);
                p->N[action]++;
                v = -v;
            }
            
            games[game_i].sims_done++;
        }
    }

    py::tuple get_train_examples() {
        // Flatten boards
        std::vector<float> fb;
        for (auto& b : train_boards) {
            for (auto x : b) fb.push_back((float)x);
        }
        // Flatten pis
        std::vector<float> fp;
        for (auto& p : train_pis) {
            for (auto x : p) fp.push_back(x);
        }
        
        int N = train_boards.size();
        int a_size = board_size * board_size + 1;
        
        py::array_t<float> py_boards({N, board_size, board_size}, fb.data());
        py::array_t<float> py_pis({N, a_size}, fp.data());
        py::array_t<float> py_vs({N}, train_vs.data());
        
        return py::make_tuple(py_boards, py_pis, py_vs);
    }
};








class ParallelArena {
private:
    int num_games;
    int num_sims;
    int board_size;
    float cpuct_base = 1.25f;
    float cpuct_init = 100.0f;
    
    OthelloGame game;
    
    struct GameState {
        std::mt19937 rng;

        std::vector<int> current_board;
        int current_player;
        int model_for_p1;
        int model_for_p2;
        
        std::shared_ptr<Node> root;
        std::vector<std::shared_ptr<Node>> search_path;
        
        int sims_done = 0;
        bool is_finished = false;
        int move_count = 0;
    };
    
    std::vector<GameState> games;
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
    ParallelArena(int num_games_total, int sims, int size, float cpuct_init_val = 100.0f)
        : num_games(num_games_total), num_sims(sims), board_size(size), game(size), cpuct_init(cpuct_init_val) {
        
        games.resize(num_games);
        for (int i = 0; i < num_games; ++i) {
            games[i].rng.seed(42 + i);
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
            games[i].sims_done = 0;
            games[i].is_finished = false;
            games[i].move_count = 0;
        }
    }
    
    bool is_finished() {
        return total_games_completed >= num_games;
    }
    
    py::array_t<float> get_states_to_evaluate(int player_model) {
        std::vector<int>& need_eval = (player_model == 1) ? need_eval_model1 : need_eval_model2;
        need_eval.clear();
        std::vector<float> flat_boards;
        
        std::vector<int> local_needs(num_games, 0);
        #pragma omp parallel for
        for (int i = 0; i < num_games; ++i) {
            if (games[i].is_finished) continue;
            
            int active_model = (games[i].current_player == 1) ? games[i].model_for_p1 : games[i].model_for_p2;
            if (active_model != player_model) continue;
            
            if (games[i].sims_done >= num_sims) {
                int best_action = -1;
                int action_size = board_size * board_size + 1;
                
                // 評価戦の手の選択:
                // 最初の4手は訪問回数に比例した確率的選択 (temp=1)
                //   → 50ゲームが50種類の異なる展開になり、統計的に意味のある勝率が計算できる
                // 5手目以降は最善手の確定的選択 (argmax)
                //   → 純粋な実力を測定する
                if (games[i].move_count < 4) {
                    int total_N = 0;
                    for (int a = 0; a < action_size; ++a) total_N += games[i].root->N[a];
                    if (total_N > 0) {
                        int rand_val = rand() % total_N;
                        int cumulative = 0;
                        for (int a = 0; a < action_size; ++a) {
                            cumulative += games[i].root->N[a];
                            if (rand_val < cumulative) {
                                best_action = a;
                                break;
                            }
                        }
                    }
                }
                
                if (best_action == -1) {
                    std::vector<int> best_actions;
                    int max_N = -1;
                    for (int a = 0; a < action_size; ++a) {
                        if (games[i].root->N[a] > max_N) {
                            max_N = games[i].root->N[a];
                            best_actions.clear();
                            best_actions.push_back(a);
                        } else if (games[i].root->N[a] == max_N && max_N != -1) {
                            best_actions.push_back(a);
                        }
                    }
                    best_action = best_actions[rand() % best_actions.size()];
                }
                games[i].move_count++;
                
                auto nxt = game.getNextState(games[i].current_board, games[i].current_player, best_action);
                games[i].current_board = nxt.first;
                games[i].current_player = nxt.second;
                
                int r = game.getGameEnded(games[i].current_board, 1);
                if (r != 0) {
                    games[i].is_finished = true;
                    #pragma omp atomic
                    total_games_completed++;
                    if (games[i].model_for_p1 == 1) { // Model 1 is First
                        if (r == 2) draws_first++;
                        else if (r == 1) m1_wins_first++;
                        else if (r == -1) m2_wins_second++;
                    } else { // Model 1 is Second
                        if (r == 2) draws_second++;
                        else if (r == 1) m2_wins_first++;
                        else if (r == -1) m1_wins_second++;
                    }
                    continue; 
                }
                
                games[i].root = std::make_shared<Node>(game.getCanonicalForm(games[i].current_board, games[i].current_player));
                games[i].sims_done = 0;
            }
            
            while (games[i].sims_done < num_sims && !games[i].is_finished) {
                games[i].search_path.clear();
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
                        auto child = games[i].search_path[step+1];
                        int action = -1;
                        for (size_t a = 0; a < p->children.size(); ++a) {
                            if (p->children[a] == child) { action = a; break; }
                        }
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
        
        int N = need_eval.size();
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
                auto child = games[game_i].search_path[step+1];
                int action = -1;
                for (size_t a = 0; a < p->children.size(); ++a) {
                    if (p->children[a] == child) { action = a; break; }
                }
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
};

PYBIND11_MODULE(fast_mcts, m) {
    py::class_<ParallelSelfPlay>(m, "ParallelSelfPlay")
        .def(py::init<int, int, int, int, float, float, int>(),
             py::arg("num_games_parallel"),
             py::arg("total_games"),
             py::arg("sims"),
             py::arg("size"),
             py::arg("cpuct_init_val") = 100.0f,
             py::arg("dir_alpha") = 1.0f,
             py::arg("temp_thresh") = 4)
        .def("get_states_to_evaluate", &ParallelSelfPlay::get_states_to_evaluate)
        .def("set_evaluations", &ParallelSelfPlay::set_evaluations)
        .def("is_finished", &ParallelSelfPlay::is_finished)
        .def("get_train_examples", &ParallelSelfPlay::get_train_examples);

    py::class_<ParallelArena>(m, "ParallelArena")
        .def(py::init<int, int, int, float>(),
             py::arg("num_games_total"),
             py::arg("sims"),
             py::arg("size"),
             py::arg("cpuct_init_val") = 100.0f)
        .def("is_finished", &ParallelArena::is_finished)
        .def("get_states_to_evaluate", &ParallelArena::get_states_to_evaluate)
        .def("set_evaluations", &ParallelArena::set_evaluations)
        .def("get_results", &ParallelArena::get_results);
}
